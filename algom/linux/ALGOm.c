#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <curl/curl.h>
#include <errno.h>
#include <gio/gio.h>
#include <glib.h>
#include <gtk/gtk.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "download_progress.h"
#include "stale_partials.h"

static const char *MODEL_NAME = "LFM3-1.7B-QAD-Q4_0.gguf";
static const char *MODEL_URL =
    "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/"
    "LFM3-1.7B-QAD-Q4_0.gguf";
static const char *SHA_A =
    "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452";
static const char *SHA_B =
    "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4";

typedef struct {
    GtkWidget *window;
    GtkWidget *status_label;
    GtkWidget *detail_label;
    GtkWidget *progress_bar;
    GtkWidget *start_button;
    GtkWidget *stop_button;
    GtkWidget *download_button;
    GPid server_pid;
    guint child_watch_id;
    bool model_ready;
    bool downloading;
    bool stopping_server;
    gint cancel_download;
} AlgoController;

typedef struct {
    AlgoController *ctrl;
    char *status;
    char *detail;
    double fraction;
    bool show_progress;
    bool model_ready;
    bool downloading;
    bool done;
} UiUpdate;

static void get_model_directory(char *out, size_t out_len) {
    const char *override = g_getenv("NANOS_MODEL_DIR");
    if (override && override[0] != '\0') {
        g_strlcpy(out, override, out_len);
        return;
    }
    const char *home = g_get_home_dir();
    g_snprintf(out, out_len, "%s/.nanos/models", home ? home : ".");
}

static void get_model_path(char *out, size_t out_len) {
    char dir[1024];
    get_model_directory(dir, sizeof(dir));
    g_snprintf(out, out_len, "%s/%s", dir, MODEL_NAME);
}

static gboolean find_bridge_binary(char *out, size_t out_len) {
    char *self = g_file_read_link("/proc/self/exe", NULL);
    if (!self) return FALSE;
    char *dir = g_path_get_dirname(self);
    g_free(self);

    g_snprintf(out, out_len, "%s/algo-nanos-bridge", dir);
    if (g_file_test(out, G_FILE_TEST_IS_EXECUTABLE)) {
        g_free(dir);
        return TRUE;
    }
    g_snprintf(out, out_len, "%s/../Resources/algo-nanos-bridge", dir);
    g_free(dir);
    return g_file_test(out, G_FILE_TEST_IS_EXECUTABLE);
}

static void update_buttons(AlgoController *ctrl) {
    gboolean running = ctrl->server_pid > 0;
    gtk_widget_set_sensitive(ctrl->start_button, ctrl->model_ready && !running && !ctrl->downloading);
    gtk_widget_set_sensitive(ctrl->stop_button, running);
    gtk_widget_set_sensitive(ctrl->download_button, !ctrl->model_ready && !running && !ctrl->downloading);
}

static void set_status(AlgoController *ctrl, const char *status, const char *detail) {
    if (status) gtk_label_set_text(GTK_LABEL(ctrl->status_label), status);
    if (detail) gtk_label_set_text(GTK_LABEL(ctrl->detail_label), detail);
}

static gboolean verify_model_sha256(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return FALSE;
    GChecksum *sum = g_checksum_new(G_CHECKSUM_SHA256);
    uint8_t buf[64 * 1024];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        g_checksum_update(sum, buf, (gssize)n);
    }
    int err = ferror(fp);
    fclose(fp);
    if (err) {
        g_checksum_free(sum);
        return FALSE;
    }
    const char *hex = g_checksum_get_string(sum);
    gboolean ok = g_ascii_strcasecmp(hex, SHA_A) == 0 || g_ascii_strcasecmp(hex, SHA_B) == 0;
    g_checksum_free(sum);
    return ok;
}

static gboolean apply_ui_update(gpointer data) {
    UiUpdate *u = (UiUpdate *)data;
    AlgoController *ctrl = u->ctrl;
    set_status(ctrl, u->status, u->detail);
    if (u->show_progress) {
        gtk_widget_show(ctrl->progress_bar);
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(ctrl->progress_bar), u->fraction);
    } else {
        gtk_widget_hide(ctrl->progress_bar);
    }
    if (u->done) {
        ctrl->model_ready = u->model_ready;
        ctrl->downloading = u->downloading;
        update_buttons(ctrl);
    }
    g_free(u->status);
    g_free(u->detail);
    g_free(u);
    return G_SOURCE_REMOVE;
}

static void post_ui_update(
    AlgoController *ctrl,
    const char *status,
    const char *detail,
    double fraction,
    bool show_progress,
    bool model_ready,
    bool downloading,
    bool done
) {
    UiUpdate *u = g_new0(UiUpdate, 1);
    u->ctrl = ctrl;
    u->status = status ? g_strdup(status) : NULL;
    u->detail = detail ? g_strdup(detail) : NULL;
    u->fraction = fraction;
    u->show_progress = show_progress;
    u->model_ready = model_ready;
    u->downloading = downloading;
    u->done = done;
    g_idle_add(apply_ui_update, u);
}

static gpointer check_model_thread(gpointer data) {
    AlgoController *ctrl = (AlgoController *)data;
    char dir[1024];
    char path[1200];
    get_model_directory(dir, sizeof(dir));
    remove_stale_partials(dir);
    get_model_path(path, sizeof(path));
    if (!g_file_test(path, G_FILE_TEST_IS_REGULAR)) {
        post_ui_update(
            ctrl,
            "Model not installed",
            "Download Liquid AI LFM3 1.7B once to use ALGO(m).",
            0.0,
            false,
            false,
            false,
            true
        );
        return NULL;
    }
    gboolean verified = verify_model_sha256(path);
    post_ui_update(
        ctrl,
        verified ? "Ready to start" : "Model verification failed",
        verified
            ? "Liquid AI LFM3 1.7B is installed locally."
            : "Remove the invalid model file before downloading again.",
        0.0,
        false,
        verified,
        false,
        true
    );
    return NULL;
}

static void check_model(AlgoController *ctrl) {
    ctrl->model_ready = false;
    update_buttons(ctrl);
    set_status(ctrl, "Checking model...", "The model stays on this computer.");
    g_thread_unref(g_thread_new("check-model", check_model_thread, ctrl));
}

typedef struct {
    AlgoController *ctrl;
    FILE *fp;
    CURL *curl;
    double last_percent;
} DownloadProgress;

static size_t write_chunk(void *ptr, size_t size, size_t nmemb, void *userdata) {
    DownloadProgress *dp = (DownloadProgress *)userdata;
    if (g_atomic_int_get(&dp->ctrl->cancel_download)) return 0;
    return fwrite(ptr, size, nmemb, dp->fp);
}

static int progress_cb(void *clientp, curl_off_t dltotal, curl_off_t dlnow, curl_off_t ultotal, curl_off_t ulnow) {
    (void)ultotal;
    (void)ulnow;
    DownloadProgress *dp = (DownloadProgress *)clientp;
    if (g_atomic_int_get(&dp->ctrl->cancel_download)) return 1;
    long http_code = 0;
    curl_easy_getinfo(dp->curl, CURLINFO_RESPONSE_CODE, &http_code);
    double pct = download_progress_percent(http_code, dltotal, dlnow, &dp->last_percent);
    if (pct >= 0.0) {
        char detail[64];
        g_snprintf(detail, sizeof(detail), "Downloaded %.0f%%", pct);
        post_ui_update(dp->ctrl, NULL, detail, pct / 100.0, true, false, true, false);
    }
    return 0;
}

static gpointer download_model_thread(gpointer data) {
    AlgoController *ctrl = (AlgoController *)data;
    char dir[1024];
    char final_path[1200];
    char temp_path[1280];
    get_model_directory(dir, sizeof(dir));
    get_model_path(final_path, sizeof(final_path));
    if (g_mkdir_with_parents(dir, 0755) != 0) {
        post_ui_update(ctrl, "Model download failed", g_strerror(errno), 0.0, false, false, false, true);
        return NULL;
    }
    if (g_file_test(final_path, G_FILE_TEST_IS_REGULAR)) {
        check_model_thread(ctrl);
        return NULL;
    }
    g_snprintf(temp_path, sizeof(temp_path), "%s/.download-%d.part", dir, (int)getpid());
    FILE *fp = fopen(temp_path, "wb");
    if (!fp) {
        post_ui_update(ctrl, "Model download failed", g_strerror(errno), 0.0, false, false, false, true);
        return NULL;
    }

    CURL *curl = curl_easy_init();
    if (!curl) {
        fclose(fp);
        remove(temp_path);
        post_ui_update(ctrl, "Model download failed", "Could not initialize network transfer.", 0.0, false, false, false, true);
        return NULL;
    }

    DownloadProgress dp = { .ctrl = ctrl, .fp = fp, .curl = curl, .last_percent = -1.0 };
    curl_easy_setopt(curl, CURLOPT_URL, MODEL_URL);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_chunk);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &dp);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress_cb);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &dp);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);

    CURLcode res = curl_easy_perform(curl);
    curl_easy_cleanup(curl);
    fclose(fp);

    if (res != CURLE_OK) {
        remove(temp_path);
        post_ui_update(
            ctrl,
            "Model download failed",
            curl_easy_strerror(res),
            0.0,
            false,
            false,
            false,
            true
        );
        return NULL;
    }

    post_ui_update(ctrl, "Verifying model...", "Checking SHA-256 digest.", 0.0, false, false, true, false);
    if (!verify_model_sha256(temp_path)) {
        remove(temp_path);
        post_ui_update(
            ctrl,
            "Model verification failed",
            "The model did not pass verification.",
            0.0,
            false,
            false,
            false,
            true
        );
        return NULL;
    }
    if (rename(temp_path, final_path) != 0) {
        remove(temp_path);
        post_ui_update(ctrl, "Model download failed", g_strerror(errno), 0.0, false, false, false, true);
        return NULL;
    }
    check_model_thread(ctrl);
    return NULL;
}

static void on_download_clicked(GtkButton *btn, gpointer data) {
    (void)btn;
    AlgoController *ctrl = (AlgoController *)data;
    if (ctrl->downloading || ctrl->server_pid > 0) return;
    g_atomic_int_set(&ctrl->cancel_download, 0);
    ctrl->downloading = true;
    update_buttons(ctrl);
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(ctrl->progress_bar), 0.0);
    gtk_widget_show(ctrl->progress_bar);
    set_status(ctrl, "Downloading model...", "Liquid AI LFM3 1.7B is about 1.0 GB.");
    g_thread_unref(g_thread_new("download-model", download_model_thread, ctrl));
}

static bool port_11435_in_use(void) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) return false;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(11435);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = connect(sock, (struct sockaddr *)&addr, sizeof(addr));
    close(sock);
    return rc == 0;
}

static void on_child_exit(GPid pid, gint status, gpointer data) {
    AlgoController *ctrl = (AlgoController *)data;
    g_spawn_close_pid(pid);
    if (ctrl->server_pid != pid) return;
    ctrl->server_pid = 0;
    ctrl->child_watch_id = 0;
    bool expected = ctrl->stopping_server || (WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ctrl->stopping_server = false;
    set_status(
        ctrl,
        expected ? "nanos stopped" : "nanos stopped unexpectedly",
        "The local server is off."
    );
    update_buttons(ctrl);
}

static void on_start_clicked(GtkButton *btn, gpointer data) {
    (void)btn;
    AlgoController *ctrl = (AlgoController *)data;
    if (!ctrl->model_ready || ctrl->server_pid > 0) return;
    if (port_11435_in_use()) {
        set_status(ctrl, "Port 11435 is already in use", "Stop the other local service before starting nanos.");
        return;
    }
    char bin_path[1200];
    if (!find_bridge_binary(bin_path, sizeof(bin_path))) {
        set_status(ctrl, "Could not start nanos", "Missing algo-nanos-bridge next to ALGOm.");
        return;
    }

    char *argv[] = { bin_path, NULL };
    GPid pid = 0;
    GError *err = NULL;
    if (!g_spawn_async(NULL, argv, NULL, G_SPAWN_DO_NOT_REAP_CHILD, NULL, NULL, &pid, &err)) {
        set_status(ctrl, "Could not start nanos", err ? err->message : "Launch failed.");
        if (err) g_error_free(err);
        update_buttons(ctrl);
        return;
    }
    ctrl->server_pid = pid;
    ctrl->stopping_server = false;
    ctrl->child_watch_id = g_child_watch_add(pid, on_child_exit, ctrl);
    set_status(ctrl, "nanos is running", "Connect ALGO(n) to 127.0.0.1:11435.");
    update_buttons(ctrl);
}

static void on_stop_clicked(GtkButton *btn, gpointer data) {
    (void)btn;
    AlgoController *ctrl = (AlgoController *)data;
    if (ctrl->server_pid <= 0) return;
    ctrl->stopping_server = true;
    set_status(ctrl, "Stopping nanos...", NULL);
    gtk_widget_set_sensitive(ctrl->stop_button, FALSE);
    kill(ctrl->server_pid, SIGTERM);
}

static gboolean on_window_delete(GtkWidget *w, GdkEvent *ev, gpointer data) {
    (void)w;
    (void)ev;
    AlgoController *ctrl = (AlgoController *)data;
    g_atomic_int_set(&ctrl->cancel_download, 1);
    if (ctrl->server_pid > 0) {
        ctrl->stopping_server = true;
        kill(ctrl->server_pid, SIGTERM);
    }
    gtk_main_quit();
    return FALSE;
}

int main(int argc, char **argv) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    gtk_init(&argc, &argv);

    AlgoController ctrl = { 0 };
    ctrl.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(ctrl.window), "ALGO(m)");
    gtk_window_set_default_size(GTK_WINDOW(ctrl.window), 520, 310);
    gtk_window_set_resizable(GTK_WINDOW(ctrl.window), FALSE);
    gtk_container_set_border_width(GTK_CONTAINER(ctrl.window), 24);
    {
        char *self = g_file_read_link("/proc/self/exe", NULL);
        if (self) {
            char *dir = g_path_get_dirname(self);
            char *icon_path = g_strdup_printf("%s/ALGOm.png", dir);
            if (g_file_test(icon_path, G_FILE_TEST_IS_REGULAR)) {
                gtk_window_set_icon_from_file(GTK_WINDOW(ctrl.window), icon_path, NULL);
            }
            g_free(icon_path);
            g_free(dir);
            g_free(self);
        }
    }
    g_signal_connect(ctrl.window, "delete-event", G_CALLBACK(on_window_delete), &ctrl);

    GtkWidget *root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_add(GTK_CONTAINER(ctrl.window), root);

    GtkWidget *title = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(title), "<span size='xx-large' weight='bold'>ALGO(m)</span>");
    gtk_widget_set_halign(title, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(root), title, FALSE, FALSE, 0);

    GtkWidget *subtitle = gtk_label_new("Your local AI model runner");
    gtk_widget_set_halign(subtitle, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(root), subtitle, FALSE, FALSE, 0);

    ctrl.status_label = gtk_label_new("Checking model...");
    gtk_widget_set_halign(ctrl.status_label, GTK_ALIGN_START);
    gtk_widget_set_margin_top(ctrl.status_label, 12);
    gtk_box_pack_start(GTK_BOX(root), ctrl.status_label, FALSE, FALSE, 0);

    ctrl.detail_label = gtk_label_new("The model stays on this computer.");
    gtk_label_set_line_wrap(GTK_LABEL(ctrl.detail_label), TRUE);
    gtk_widget_set_halign(ctrl.detail_label, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(root), ctrl.detail_label, FALSE, FALSE, 0);

    ctrl.progress_bar = gtk_progress_bar_new();
    gtk_widget_set_no_show_all(ctrl.progress_bar, TRUE);
    gtk_box_pack_start(GTK_BOX(root), ctrl.progress_bar, FALSE, FALSE, 4);

    GtkWidget *buttons = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_set_margin_top(buttons, 10);
    ctrl.start_button = gtk_button_new_with_label("Start nanos");
    ctrl.stop_button = gtk_button_new_with_label("Stop nanos");
    ctrl.download_button = gtk_button_new_with_label("Download model");
    g_signal_connect(ctrl.start_button, "clicked", G_CALLBACK(on_start_clicked), &ctrl);
    g_signal_connect(ctrl.stop_button, "clicked", G_CALLBACK(on_stop_clicked), &ctrl);
    g_signal_connect(ctrl.download_button, "clicked", G_CALLBACK(on_download_clicked), &ctrl);
    gtk_box_pack_start(GTK_BOX(buttons), ctrl.start_button, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(buttons), ctrl.stop_button, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(buttons), ctrl.download_button, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(root), buttons, FALSE, FALSE, 0);

    GtkWidget *footer = gtk_label_new("For the local ALGO(n) experiment: 127.0.0.1:11435");
    gtk_widget_set_halign(footer, GTK_ALIGN_START);
    gtk_widget_set_margin_top(footer, 12);
    gtk_box_pack_end(GTK_BOX(root), footer, FALSE, FALSE, 0);

    gtk_widget_show_all(ctrl.window);
    check_model(&ctrl);
    gtk_main();

    curl_global_cleanup();
    return 0;
}
