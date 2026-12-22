#ifndef ALGOM_STALE_PARTIALS_H
#define ALGOM_STALE_PARTIALS_H

#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/types.h>
#include <unistd.h>

/* A launcher closed or killed mid-download leaves its .download-<pid>.part behind, up to 1 GB each.
   Removes those whose process no longer exists and returns how many were removed. */
static inline int remove_stale_partials(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    int removed = 0;
    struct dirent *entry;
    while ((entry = readdir(d)) != NULL) {
        const char *name = entry->d_name;
        int pid = 0;
        int end = 0;
        if (sscanf(name, ".download-%d.part%n", &pid, &end) != 1 || end == 0 || name[end] != '\0') continue;
        if (pid <= 0 || pid == (int)getpid()) continue;
        /* Anything but "no such process" may be a download still running. */
        if (kill((pid_t)pid, 0) == 0 || errno != ESRCH) continue;
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (remove(path) == 0) removed++;
    }
    closedir(d);
    return removed;
}

#endif
