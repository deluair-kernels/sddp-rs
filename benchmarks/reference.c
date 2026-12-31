#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static double coeff[16][33][16], states[4096][32], output[4096];

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void evaluate(void) {
    for (int i = 0; i < 4096; ++i) {
        double best[16] = {0};
        for (int b = 0; b < 16; ++b) {
            double v[16];
            for (int k = 0; k < 16; ++k) v[k] = coeff[b][0][k];
            for (int j = 0; j < 32; ++j)
                for (int k = 0; k < 16; ++k)
                    v[k] += states[i][j] * coeff[b][j+1][k];
            for (int k = 0; k < 16; ++k)
                best[k] = best[k] > v[k] ? best[k] : v[k];
        }
        double y = 0;
        for (int k = 0; k < 16; ++k) y = y > best[k] ? y : best[k];
        output[i] = y;
    }
}

int main(void) {
    for (int m = 0; m < 256; ++m) {
        coeff[m/16][0][m%16] = 2 * __builtin_popcount(m);
        for (int j = 0; j < 32; ++j)
            coeff[m/16][j+1][m%16] = -((m >> (j/4)) & 1);
    }
    for (int i = 0; i < 4096; ++i)
        for (int j = 0; j < 32; ++j)
            states[i][j] = (((i*32+j)*73+i*19)%1024)/1024.0;
    for (int r = 0; r < 10; ++r) {
        uint64_t start = now();
        evaluate();
        uint64_t elapsed = now() - start;
        double sum = 0;
        for (int i = 0; i < 4096; ++i) sum += output[i];
        if (r) printf("%llu %.17g\n", (unsigned long long)elapsed, sum);
    }
}
