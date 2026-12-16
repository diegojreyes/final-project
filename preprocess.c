//  uint8 NHWC images -> float32 NCHW, scaled to [-1, 1].
#include <omp.h>

void normalize(const unsigned char *x, float *out, long n, long hw, long c, int threads) {
    #pragma omp parallel for num_threads(threads)

    for (long i = 0; i < n; i++) {
        for (long p = 0; p < hw; p++) {
            for (long k = 0; k < c; k++) {
                out[(i * c + k) * hw + p] = x[(i * hw + p) * c + k] / 127.5f - 1.0f;
            }
        }
    }
}
