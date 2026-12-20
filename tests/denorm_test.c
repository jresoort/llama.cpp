// Calibrate perf events for SSE denormal assists and measure their cost.
// Mimics one GDN token step on a 128x128 state: scale, dot with k, mad, dot with q.
// Build: gcc -O2 -msse4.2 -o denorm_test denorm_test.c
// Run:   ./denorm_test normal|denorm|ftz [iters]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <xmmintrin.h>

#define S_V 128

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float dot(const float * a, const float * b) {
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < S_V; i += 4) {
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_load_ps(a + i), _mm_load_ps(b + i)));
    }
    float t[4];
    _mm_storeu_ps(t, acc);
    return t[0] + t[1] + t[2] + t[3];
}

int main(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "denorm";
    const int iters   = argc > 2 ? atoi(argv[2]) : 2000;

    const int denorm = strcmp(mode, "normal") != 0;
    if (strcmp(mode, "ftz") == 0) {
        _mm_setcsr(_mm_getcsr() | 0x8040); // FTZ | DAZ
    }

    float * s = aligned_alloc(16, S_V * S_V * sizeof(float));
    float * k = aligned_alloc(16, S_V * sizeof(float));
    float * q = aligned_alloc(16, S_V * sizeof(float));
    for (int i = 0; i < S_V; i++) {
        k[i] = 0.05f + i * 1e-4f;
        q[i] = 0.07f - i * 1e-4f;
    }
    // decay is read at run time so the compiler cannot drop the multiply
    const float init  = denorm ? 1e-40f : 1e-3f;
    const float decay = argc > 3 ? (float) atof(argv[3]) : 1.0f;
    for (int i = 0; i < S_V * S_V; i++) {
        s[i] = init;
    }

    float out_sum = 0.0f;
    const double t0 = now_s();
    for (int it = 0; it < iters; it++) {
        const __m128 vd = _mm_set1_ps(decay);
        for (int i = 0; i < S_V * S_V; i += 4) {
            _mm_store_ps(s + i, _mm_mul_ps(_mm_load_ps(s + i), vd));
        }
        for (int j = 0; j < S_V; j++) {
            float * row = s + j * S_V;
            // zero delta in denorm mode keeps the state denormal; same work in both modes
            const float d     = dot(row, k);
            const float delta = denorm ? d * 0.0f : (1e-3f - d) * 1e-6f;
            const __m128 vdel = _mm_set1_ps(delta);
            for (int i = 0; i < S_V; i += 4) {
                _mm_store_ps(row + i, _mm_add_ps(_mm_load_ps(row + i), _mm_mul_ps(_mm_load_ps(k + i), vdel)));
            }
            out_sum += dot(row, q);
        }
    }
    const double dt = now_s() - t0;

    printf("mode=%s iters=%d mxcsr=0x%04x state[0]=%g out_sum=%g\n", mode, iters, _mm_getcsr(), s[0], out_sum);
    printf("%.3f us per token step, %.2f ns per state element\n", dt / iters * 1e6, dt / iters / (S_V * S_V) * 1e9);

    free(s);
    free(k);
    free(q);
    return 0;
}
