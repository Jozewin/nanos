/* Run: cc -Wall -Wextra download_progress_test.c -o /tmp/download_progress_test && /tmp/download_progress_test */
#include <stdio.h>

#include "download_progress.h"

static int failures = 0;

static void expect(int ok, const char *what) {
    if (ok) return;
    printf("FAIL: %s\n", what);
    failures++;
}

int main(void) {
    const int64_t model = 1049615680; /* LFM3-1.7B-QAD-Q4_0.gguf */
    double last = -1.0;
    double pct;

    /* Hugging Face answers the model URL with a 302 that carries a 1072-byte body. */
    expect(download_progress_percent(302, 1072, 536, &last) < 0, "half of a redirect body is not progress");
    expect(download_progress_percent(302, 1072, 1072, &last) < 0, "a finished redirect body is not 100%");

    /* The model itself must then report from the start, in 1% steps. */
    pct = download_progress_percent(200, model, 0, &last);
    expect(pct == 0.0, "the model transfer starts at 0%");
    expect(download_progress_percent(200, model, model / 200, &last) < 0, "under a 1% step shows nothing new");
    pct = download_progress_percent(200, model, model / 2, &last);
    expect(pct > 49.9 && pct < 50.1, "half of the model is 50%");
    pct = download_progress_percent(200, model, model, &last);
    expect(pct == 100.0, "the whole model is 100%");

    /* No Content-Length yet. */
    last = -1.0;
    expect(download_progress_percent(200, 0, 4096, &last) < 0, "an unknown size shows nothing");

    if (failures) return 1;
    puts("download_progress_test: ok");
    return 0;
}
