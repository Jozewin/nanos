#ifndef ALGOM_DOWNLOAD_PROGRESS_H
#define ALGOM_DOWNLOAD_PROGRESS_H

#include <stdint.h>

/* Percent to show for one transfer tick, or a negative value when there is nothing new to show. */
static inline double download_progress_percent(long http_code, int64_t dltotal, int64_t dlnow, double *last_percent) {
    /* A followed redirect has a small body of its own; counted, it shows 100% before the model starts. */
    if (http_code / 100 != 2 || dltotal <= 0) return -1.0;
    double pct = ((double)dlnow * 100.0) / (double)dltotal;
    if (pct - *last_percent < 1.0 && dlnow != dltotal) return -1.0;
    *last_percent = pct;
    return pct;
}

#endif
