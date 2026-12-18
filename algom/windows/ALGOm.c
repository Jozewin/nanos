#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <commctrl.h>
#include <wininet.h>
#include <bcrypt.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <wchar.h>

#define IDI_APP_ICON 101
#define IDC_START_BTN 201
#define IDC_STOP_BTN 202
#define IDC_DOWNLOAD_BTN 203
#define IDC_PROGRESS 204

#define WM_APP_UI_UPDATE (WM_APP + 1)
#define WM_APP_SERVER_EXITED (WM_APP + 2)

static const wchar_t *MODEL_NAME = L"LFM3-1.7B-QAD-Q4_0.gguf";
static const wchar_t *MODEL_URL =
    L"https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/"
    L"LFM3-1.7B-QAD-Q4_0.gguf";
static const wchar_t *SHA_A =
    L"43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452";
static const wchar_t *SHA_B =
    L"3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4";

typedef struct {
    wchar_t status[128];
    wchar_t detail[256];
    bool has_status;
    bool has_detail;
    int progress_pct;
    bool show_progress;
    bool model_ready;
    bool downloading;
    bool done;
} UiUpdateMsg;

static HWND g_hwnd = NULL;
static HWND g_status = NULL;
static HWND g_detail = NULL;
static HWND g_progress = NULL;
static HWND g_start_btn = NULL;
static HWND g_stop_btn = NULL;
static HWND g_download_btn = NULL;

static HFONT g_font_title = NULL;
static HFONT g_font_status = NULL;
static HFONT g_font_body = NULL;
static HFONT g_font_small = NULL;

static HANDLE g_server_process = NULL;
static HANDLE g_job = NULL;
static volatile LONG g_cancel_download = 0;
static bool g_model_ready = false;
static bool g_downloading = false;
static bool g_stopping_server = false;

static void update_buttons(void) {
    BOOL running = g_server_process != NULL;
    EnableWindow(g_start_btn, g_model_ready && !running && !g_downloading);
    EnableWindow(g_stop_btn, running);
    EnableWindow(g_download_btn, !g_model_ready && !running && !g_downloading);
}

static void post_ui_update(
    const wchar_t *status,
    const wchar_t *detail,
    int progress_pct,
    bool show_progress,
    bool model_ready,
    bool downloading,
    bool done
) {
    UiUpdateMsg *msg = (UiUpdateMsg *)calloc(1, sizeof(UiUpdateMsg));
    if (!msg) return;
    if (status) {
        wcsncpy_s(msg->status, 128, status, _TRUNCATE);
        msg->has_status = true;
    }
    if (detail) {
        wcsncpy_s(msg->detail, 256, detail, _TRUNCATE);
        msg->has_detail = true;
    }
    msg->progress_pct = progress_pct;
    msg->show_progress = show_progress;
    msg->model_ready = model_ready;
    msg->downloading = downloading;
    msg->done = done;
    if (g_hwnd) PostMessageW(g_hwnd, WM_APP_UI_UPDATE, 0, (LPARAM)msg);
    else free(msg);
}

static void get_model_directory(wchar_t *out, size_t out_len) {
    wchar_t override[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"NANOS_MODEL_DIR", override, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        wcsncpy_s(out, out_len, override, _TRUNCATE);
        return;
    }
    wchar_t home[MAX_PATH];
    n = GetEnvironmentVariableW(L"USERPROFILE", home, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        swprintf_s(out, out_len, L"%s\\.nanos\\models", home);
        return;
    }
    wcscpy_s(out, out_len, L".\\.nanos\\models");
}

static void get_model_path(wchar_t *out, size_t out_len) {
    wchar_t dir[MAX_PATH];
    get_model_directory(dir, MAX_PATH);
    swprintf_s(out, out_len, L"%s\\%s", dir, MODEL_NAME);
}

static bool ensure_directory_tree(const wchar_t *path) {
    wchar_t tmp[MAX_PATH];
    wcsncpy_s(tmp, MAX_PATH, path, _TRUNCATE);
    size_t len = wcslen(tmp);
    for (size_t i = 0; i < len; i++) {
        if ((tmp[i] == L'\\' || tmp[i] == L'/') && i > 0) {
            if (tmp[i - 1] == L':') continue;
            wchar_t saved = tmp[i];
            tmp[i] = L'\0';
            CreateDirectoryW(tmp, NULL);
            tmp[i] = saved;
        }
    }
    return CreateDirectoryW(tmp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS;
}

static bool verify_model_sha256(const wchar_t *path) {
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (file == INVALID_HANDLE_VALUE) return false;

    BCRYPT_ALG_HANDLE alg = NULL;
    BCRYPT_HASH_HANDLE hash = NULL;
    bool ok = false;
    BYTE digest[32];
    BYTE buf[64 * 1024];

    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, NULL, 0) != 0) goto cleanup;
    if (BCryptCreateHash(alg, &hash, NULL, 0, NULL, 0, 0) != 0) goto cleanup;

    DWORD read_bytes = 0;
    while (ReadFile(file, buf, sizeof(buf), &read_bytes, NULL) && read_bytes > 0) {
        if (BCryptHashData(hash, buf, read_bytes, 0) != 0) goto cleanup;
    }
    if (BCryptFinishHash(hash, digest, sizeof(digest), 0) != 0) goto cleanup;

    wchar_t hex[65];
    for (int i = 0; i < 32; i++) {
        swprintf_s(hex + i * 2, 3, L"%02x", digest[i]);
    }
    hex[64] = L'\0';
    ok = (_wcsicmp(hex, SHA_A) == 0) || (_wcsicmp(hex, SHA_B) == 0);

cleanup:
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    CloseHandle(file);
    return ok;
}

static void run_check_model_sync(void) {
    wchar_t path[MAX_PATH];
    get_model_path(path, MAX_PATH);
    DWORD attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) {
        post_ui_update(
            L"Model not installed",
            L"Download Liquid AI LFM3 1.7B once to use ALGO(m).",
            0,
            false,
            false,
            false,
            true
        );
        return;
    }
    bool verified = verify_model_sha256(path);
    post_ui_update(
        verified ? L"Ready to start" : L"Model verification failed",
        verified
            ? L"Liquid AI LFM3 1.7B is installed locally."
            : L"Remove the invalid model file before downloading again.",
        0,
        false,
        verified,
        false,
        true
    );
}

static DWORD WINAPI check_model_worker(LPVOID unused) {
    (void)unused;
    run_check_model_sync();
    return 0;
}

static void start_check_model(void) {
    g_model_ready = false;
    update_buttons();
    SetWindowTextW(g_status, L"Checking model...");
    SetWindowTextW(g_detail, L"The model stays on this computer.");
    HANDLE th = CreateThread(NULL, 0, check_model_worker, NULL, 0, NULL);
    if (th) CloseHandle(th);
}

static DWORD WINAPI download_model_worker(LPVOID unused) {
    (void)unused;
    wchar_t dir[MAX_PATH];
    wchar_t final_path[MAX_PATH];
    wchar_t temp_path[MAX_PATH];
    get_model_directory(dir, MAX_PATH);
    get_model_path(final_path, MAX_PATH);

    if (!ensure_directory_tree(dir)) {
        post_ui_update(L"Model download failed", L"Could not create ~/.nanos/models directory.", 0, false, false, false, true);
        return 0;
    }
    if (GetFileAttributesW(final_path) != INVALID_FILE_ATTRIBUTES) {
        run_check_model_sync();
        return 0;
    }
    swprintf_s(temp_path, MAX_PATH, L"%s\\.download-%lu.part", dir, (unsigned long)GetCurrentProcessId());

    HINTERNET inet = InternetOpenW(L"ALGO(m)/0.1", INTERNET_OPEN_TYPE_PRECONFIG, NULL, NULL, 0);
    if (!inet) {
        post_ui_update(L"Model download failed", L"Could not initialize network session.", 0, false, false, false, true);
        return 0;
    }
    HINTERNET url = InternetOpenUrlW(
        inet,
        MODEL_URL,
        NULL,
        0,
        INTERNET_FLAG_RELOAD | INTERNET_FLAG_NO_CACHE_WRITE | INTERNET_FLAG_SECURE,
        0
    );
    if (!url) {
        InternetCloseHandle(inet);
        post_ui_update(L"Model download failed", L"Could not reach Hugging Face model host.", 0, false, false, false, true);
        return 0;
    }

    DWORD status_code = 0;
    DWORD status_size = sizeof(status_code);
    HttpQueryInfoW(url, HTTP_QUERY_STATUS_CODE | HTTP_QUERY_FLAG_NUMBER, &status_code, &status_size, NULL);
    if (status_code != 200) {
        InternetCloseHandle(url);
        InternetCloseHandle(inet);
        post_ui_update(L"Model download failed", L"Model download returned a non-200 HTTP status.", 0, false, false, false, true);
        return 0;
    }

    unsigned long long content_len = 0;
    wchar_t len_buf[64];
    DWORD len_size = sizeof(len_buf);
    if (HttpQueryInfoW(url, HTTP_QUERY_CONTENT_LENGTH, len_buf, &len_size, NULL)) {
        content_len = _wcstoui64(len_buf, NULL, 10);
    }

    HANDLE file = CreateFileW(temp_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        InternetCloseHandle(url);
        InternetCloseHandle(inet);
        post_ui_update(L"Model download failed", L"Could not write temporary model file.", 0, false, false, false, true);
        return 0;
    }

    BYTE buf[64 * 1024];
    DWORD bytes_read = 0;
    unsigned long long total_written = 0;
    int last_pct = -1;
    bool ok = true;

    while (!InterlockedCompareExchange(&g_cancel_download, 0, 0) &&
           InternetReadFile(url, buf, sizeof(buf), &bytes_read) &&
           bytes_read > 0) {
        DWORD written = 0;
        if (!WriteFile(file, buf, bytes_read, &written, NULL) || written != bytes_read) {
            ok = false;
            break;
        }
        total_written += written;
        if (content_len > 0) {
            int pct = (int)((total_written * 100ULL) / content_len);
            if (pct != last_pct) {
                last_pct = pct;
                wchar_t msg[64];
                swprintf_s(msg, 64, L"Downloaded %d%%", pct);
                post_ui_update(NULL, msg, pct, true, false, true, false);
            }
        }
    }

    CloseHandle(file);
    InternetCloseHandle(url);
    InternetCloseHandle(inet);

    if (!ok || InterlockedCompareExchange(&g_cancel_download, 0, 0)) {
        DeleteFileW(temp_path);
        post_ui_update(L"Model download failed", L"Transfer did not complete.", 0, false, false, false, true);
        return 0;
    }

    post_ui_update(L"Verifying model...", L"Checking SHA-256 digest.", 0, false, false, true, false);
    if (!verify_model_sha256(temp_path)) {
        DeleteFileW(temp_path);
        post_ui_update(L"Model verification failed", L"The model did not pass verification.", 0, false, false, false, true);
        return 0;
    }
    if (!MoveFileExW(temp_path, final_path, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(temp_path);
        post_ui_update(L"Model download failed", L"Could not finalize model file.", 0, false, false, false, true);
        return 0;
    }
    run_check_model_sync();
    return 0;
}

static bool port_11435_in_use(void) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    struct sockaddr_in addr;
    ZeroMemory(&addr, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(11435);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = connect(s, (struct sockaddr *)&addr, sizeof(addr));
    closesocket(s);
    return rc == 0;
}

static DWORD WINAPI wait_server_worker(LPVOID proc_handle) {
    HANDLE proc = (HANDLE)proc_handle;
    WaitForSingleObject(proc, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(proc, &exit_code);
    if (g_hwnd) PostMessageW(g_hwnd, WM_APP_SERVER_EXITED, (WPARAM)exit_code, (LPARAM)proc);
    return 0;
}

static void start_server(void) {
    if (!g_model_ready || g_server_process) return;
    EnableWindow(g_start_btn, FALSE);
    SetWindowTextW(g_status, L"Starting nanos...");
    SetWindowTextW(g_detail, L"Checking local port 11435.");

    if (port_11435_in_use()) {
        SetWindowTextW(g_status, L"Port 11435 is already in use");
        SetWindowTextW(g_detail, L"Stop the other local service before starting nanos.");
        update_buttons();
        return;
    }

    wchar_t exe_dir[MAX_PATH];
    GetModuleFileNameW(NULL, exe_dir, MAX_PATH);
    wchar_t *slash = wcsrchr(exe_dir, L'\\');
    if (slash) *slash = L'\0';

    wchar_t bridge_path[MAX_PATH];
    swprintf_s(bridge_path, MAX_PATH, L"%s\\algo-nanos-bridge.exe", exe_dir);
    if (GetFileAttributesW(bridge_path) == INVALID_FILE_ATTRIBUTES) {
        SetWindowTextW(g_status, L"Could not start nanos");
        SetWindowTextW(g_detail, L"Missing algo-nanos-bridge.exe next to ALGOm.exe.");
        update_buttons();
        return;
    }

    wchar_t cmd[MAX_PATH + 4];
    swprintf_s(cmd, MAX_PATH + 4, L"\"%s\"", bridge_path);
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    if (!CreateProcessW(bridge_path, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, exe_dir, &si, &pi)) {
        SetWindowTextW(g_status, L"Could not start nanos");
        SetWindowTextW(g_detail, L"Could not launch algo-nanos-bridge.exe.");
        update_buttons();
        return;
    }
    CloseHandle(pi.hThread);
    if (g_job) AssignProcessToJobObject(g_job, pi.hProcess);
    g_server_process = pi.hProcess;
    g_stopping_server = false;

    SetWindowTextW(g_status, L"nanos is running");
    SetWindowTextW(g_detail, L"Connect ALGO(n) to 127.0.0.1:11435.");
    update_buttons();

    HANDLE waiter = CreateThread(NULL, 0, wait_server_worker, pi.hProcess, 0, NULL);
    if (waiter) CloseHandle(waiter);
}

static void stop_server(void) {
    if (!g_server_process) return;
    g_stopping_server = true;
    SetWindowTextW(g_status, L"Stopping nanos...");
    EnableWindow(g_stop_btn, FALSE);
    TerminateProcess(g_server_process, 0);
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE: {
            g_hwnd = hwnd;
            HINSTANCE inst = GetModuleHandleW(NULL);
            g_font_title = CreateFontW(28, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g_font_status = CreateFontW(20, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g_font_body = CreateFontW(16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            g_font_small = CreateFontW(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

            HWND title = CreateWindowW(L"STATIC", L"ALGO(m)", WS_VISIBLE | WS_CHILD, 28, 22, 460, 32, hwnd, NULL, inst, NULL);
            HWND sub = CreateWindowW(L"STATIC", L"Your local AI model runner", WS_VISIBLE | WS_CHILD, 28, 56, 460, 22, hwnd, NULL, inst, NULL);
            g_status = CreateWindowW(L"STATIC", L"Checking model...", WS_VISIBLE | WS_CHILD, 28, 96, 460, 26, hwnd, NULL, inst, NULL);
            g_detail = CreateWindowW(L"STATIC", L"The model stays on this computer.", WS_VISIBLE | WS_CHILD, 28, 126, 460, 36, hwnd, NULL, inst, NULL);
            g_progress = CreateWindowExW(0, PROGRESS_CLASSW, NULL, WS_CHILD, 28, 168, 460, 14, hwnd, (HMENU)IDC_PROGRESS, inst, NULL);
            SendMessageW(g_progress, PBM_SETRANGE, 0, MAKELPARAM(0, 100));

            g_start_btn = CreateWindowW(L"BUTTON", L"Start nanos", WS_VISIBLE | WS_CHILD | WS_TABSTOP | BS_PUSHBUTTON, 28, 200, 138, 34, hwnd, (HMENU)IDC_START_BTN, inst, NULL);
            g_stop_btn = CreateWindowW(L"BUTTON", L"Stop nanos", WS_VISIBLE | WS_CHILD | WS_TABSTOP | BS_PUSHBUTTON, 178, 200, 138, 34, hwnd, (HMENU)IDC_STOP_BTN, inst, NULL);
            g_download_btn = CreateWindowW(L"BUTTON", L"Download model", WS_VISIBLE | WS_CHILD | WS_TABSTOP | BS_PUSHBUTTON, 328, 200, 160, 34, hwnd, (HMENU)IDC_DOWNLOAD_BTN, inst, NULL);
            HWND footer = CreateWindowW(L"STATIC", L"For the local ALGO(n) experiment: 127.0.0.1:11435", WS_VISIBLE | WS_CHILD, 28, 256, 460, 20, hwnd, NULL, inst, NULL);

            SendMessageW(title, WM_SETFONT, (WPARAM)g_font_title, TRUE);
            SendMessageW(sub, WM_SETFONT, (WPARAM)g_font_body, TRUE);
            SendMessageW(g_status, WM_SETFONT, (WPARAM)g_font_status, TRUE);
            SendMessageW(g_detail, WM_SETFONT, (WPARAM)g_font_body, TRUE);
            SendMessageW(g_start_btn, WM_SETFONT, (WPARAM)g_font_body, TRUE);
            SendMessageW(g_stop_btn, WM_SETFONT, (WPARAM)g_font_body, TRUE);
            SendMessageW(g_download_btn, WM_SETFONT, (WPARAM)g_font_body, TRUE);
            SendMessageW(footer, WM_SETFONT, (WPARAM)g_font_small, TRUE);

            start_check_model();
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wParam);
            if (id == IDC_START_BTN) start_server();
            else if (id == IDC_STOP_BTN) stop_server();
            else if (id == IDC_DOWNLOAD_BTN && !g_downloading && !g_server_process) {
                InterlockedExchange(&g_cancel_download, 0);
                g_downloading = true;
                update_buttons();
                SendMessageW(g_progress, PBM_SETPOS, 0, 0);
                ShowWindow(g_progress, SW_SHOW);
                SetWindowTextW(g_status, L"Downloading model...");
                SetWindowTextW(g_detail, L"Liquid AI LFM3 1.7B is about 1.0 GB.");
                HANDLE th = CreateThread(NULL, 0, download_model_worker, NULL, 0, NULL);
                if (th) CloseHandle(th);
            }
            return 0;
        }
        case WM_APP_UI_UPDATE: {
            UiUpdateMsg *u = (UiUpdateMsg *)lParam;
            if (u) {
                if (u->has_status) SetWindowTextW(g_status, u->status);
                if (u->has_detail) SetWindowTextW(g_detail, u->detail);
                if (u->show_progress) {
                    ShowWindow(g_progress, SW_SHOW);
                    SendMessageW(g_progress, PBM_SETPOS, (WPARAM)u->progress_pct, 0);
                } else {
                    ShowWindow(g_progress, SW_HIDE);
                }
                if (u->done) {
                    g_model_ready = u->model_ready;
                    g_downloading = u->downloading;
                    update_buttons();
                }
                free(u);
            }
            return 0;
        }
        case WM_APP_SERVER_EXITED: {
            HANDLE ended = (HANDLE)lParam;
            if (g_server_process == ended) {
                CloseHandle(g_server_process);
                g_server_process = NULL;
                bool expected = g_stopping_server || ((DWORD)wParam == 0);
                g_stopping_server = false;
                SetWindowTextW(g_status, expected ? L"nanos stopped" : L"nanos stopped unexpectedly");
                SetWindowTextW(g_detail, L"The local server is off.");
                update_buttons();
            }
            return 0;
        }
        case WM_CLOSE:
            InterlockedExchange(&g_cancel_download, 1);
            if (g_server_process) {
                g_stopping_server = true;
                TerminateProcess(g_server_process, 0);
            }
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            if (g_font_title) DeleteObject(g_font_title);
            if (g_font_status) DeleteObject(g_font_status);
            if (g_font_body) DeleteObject(g_font_body);
            if (g_font_small) DeleteObject(g_font_small);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, PWSTR lpCmdLine, int nCmdShow) {
    (void)hPrevInstance;
    (void)lpCmdLine;

    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    INITCOMMONCONTROLSEX icc = { sizeof(icc), ICC_PROGRESS_CLASS };
    InitCommonControlsEx(&icc);

    g_job = CreateJobObjectW(NULL, NULL);
    if (g_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info;
        ZeroMemory(&info, sizeof(info));
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }

    WNDCLASSW wc;
    ZeroMemory(&wc, sizeof(wc));
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = L"ALGOmWindow";
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hIcon = LoadIconW(hInstance, MAKEINTRESOURCEW(IDI_APP_ICON));
    RegisterClassW(&wc);

    RECT rect = { 0, 0, 520, 300 };
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&rect, style, FALSE);

    HWND hwnd = CreateWindowExW(
        0,
        L"ALGOmWindow",
        L"ALGO(m)",
        style,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        rect.right - rect.left,
        rect.bottom - rect.top,
        NULL,
        NULL,
        hInstance,
        NULL
    );

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    if (g_job) CloseHandle(g_job);
    WSACleanup();
    return (int)msg.wParam;
}
