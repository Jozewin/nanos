/* Run: cc -Wall -Wextra stale_partials_test.c -o /tmp/stale_partials_test && /tmp/stale_partials_test */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "stale_partials.h"

static int failures = 0;
static char dir[] = "/tmp/algom-partials-XXXXXX";

static void expect(int ok, const char *what) {
    if (ok) return;
    printf("FAIL: %s\n", what);
    failures++;
}

static void path_of(char *out, size_t len, const char *name) {
    snprintf(out, len, "%s/%s", dir, name);
}

static void touch(const char *name) {
    char path[512];
    path_of(path, sizeof(path), name);
    FILE *fp = fopen(path, "w");
    if (fp) fclose(fp);
}

static int exists(const char *name) {
    char path[512];
    path_of(path, sizeof(path), name);
    return access(path, F_OK) == 0;
}

int main(void) {
    if (!mkdtemp(dir)) {
        perror("mkdtemp");
        return 1;
    }

    /* A process that has exited and been reaped stands in for a launcher that was closed. */
    pid_t dead = fork();
    if (dead == 0) _exit(0);
    waitpid(dead, NULL, 0);

    char stale[64], mine[64], running[64], other_suffix[64], no_dot[64];
    snprintf(stale, sizeof(stale), ".download-%d.part", (int)dead);
    snprintf(mine, sizeof(mine), ".download-%d.part", (int)getpid());
    snprintf(running, sizeof(running), ".download-%d.part", (int)getppid());
    snprintf(other_suffix, sizeof(other_suffix), ".download-%d.partial", (int)dead);
    snprintf(no_dot, sizeof(no_dot), "download-%d.part", (int)dead);
    const char *model = "LFM3-1.7B-QAD-Q4_0.gguf";
    const char *not_a_pid = ".download-notes.part";
    const char *all[] = { stale, mine, running, other_suffix, no_dot, model, not_a_pid };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) touch(all[i]);

    expect(remove_stale_partials(dir) == 1, "exactly one file is removed");
    expect(!exists(stale), "a partial from a launcher that is gone is removed");
    expect(exists(mine), "this process's own partial is kept");
    expect(exists(running), "a partial from a process that is still running is kept");
    expect(exists(model), "the installed model is kept");
    expect(exists(other_suffix), "a file with another suffix is kept");
    expect(exists(no_dot), "a file without the leading dot is kept");
    expect(exists(not_a_pid), "a file without a process id is kept");
    expect(remove_stale_partials("/nonexistent/algom-models") == 0, "a missing folder is not an error");

    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        char path[512];
        path_of(path, sizeof(path), all[i]);
        remove(path);
    }
    rmdir(dir);

    if (failures) return 1;
    puts("stale_partials_test: ok");
    return 0;
}
