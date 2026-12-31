#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { HOURS = 8760, HORIZON = 168, WINDOWS = HOURS - HORIZON + 1, LEVELS = 16, AREAS = 2, BLOCKS = (WINDOWS+HORIZON-1)/HORIZON };
typedef struct {
    double load[HOURS], firm[LEVELS], capacity, initial;
} Input;

static Input data[AREAS];
static double output[AREAS * WINDOWS][LEVELS];

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void evaluate(const Input *restrict x, int start, int stop,
                     double (*restrict out)[LEVELS]) {
    for (int start_block = start; start_block < stop; ++start_block) {
        int offset = start_block * HORIZON;
        int n = WINDOWS - offset;
        if (n > HORIZON) n = HORIZON;
        double a[LEVELS], b[LEVELS], c[LEVELS], d[LEVELS], second[HORIZON][LEVELS];
        for (int k = 0; k < LEVELS; ++k) {
            a[k] = d[k] = 0.;
            b[k] = c[k] = -INFINITY;
        }
        for (int j = HORIZON-1; j >= 0; --j) {
            for (int k = 0; k < LEVELS; ++k) {
                double delta = x->load[offset+j] - x->firm[k];
                double u = a[k]+delta, v = b[k]+delta;
                a[k] = fmax(u, c[k]);
                b[k] = fmax(v, d[k]);
                c[k] = fmax(u-x->capacity, c[k]);
                d[k] = fmax(v-x->capacity, d[k]);
            }
            if (j < n) {
                for (int k = 0; k < LEVELS; ++k) {
                    out[offset+j][k] = fmax(a[k]-x->initial, c[k]);
                    second[j][k] = fmax(b[k]-x->initial, d[k]);
                }
            }
        }
        for (int k = 0; k < LEVELS; ++k) {
            a[k] = d[k] = 0.;
            b[k] = c[k] = -INFINITY;
        }
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < LEVELS; ++k)
                out[offset+j][k] = fmax(out[offset+j][k] + fmax(a[k], b[k]),
                                        second[j][k] + fmax(c[k], d[k]));
            if (j+1 < n) {
                for (int k = 0; k < LEVELS; ++k) {
                    double delta = x->load[offset+HORIZON+j] - x->firm[k];
                    double u = fmax(a[k], b[k]-x->capacity)+delta;
                    double v = fmax(c[k], d[k]-x->capacity)+delta;
                    b[k] = fmax(a[k], b[k]);
                    d[k] = fmax(c[k], d[k]);
                    a[k] = u;
                    c[k] = v;
                }
            }
        }
    }
}

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t begin = PTHREAD_COND_INITIALIZER, end = PTHREAD_COND_INITIALIZER;
static int epoch, active, threads, region;

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    pthread_mutex_lock(&lock);
    for (int round = 0; round < 10 * AREAS * 16; ++round) {
        while (epoch == round) pthread_cond_wait(&begin, &lock);
        int a = region;
        pthread_mutex_unlock(&lock);
        evaluate(&data[a], BLOCKS*id/threads, BLOCKS*(id+1)/threads, output+a*WINDOWS);
        pthread_mutex_lock(&lock);
        if (--active == 0) pthread_cond_signal(&end);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    threads = atoi(argv[1]);
    if (threads < 1 || threads > 256) return 1;
    FILE *in = fopen(argv[2], "rb");
    if (!in || fread(data, sizeof(data), 1, in) != 1 || fgetc(in) != EOF) return 1;
    fclose(in);
    pthread_t pool[256];
    if (threads > 1)
        for (int i = 0; i < threads; ++i)
            if (pthread_create(pool+i, NULL, worker, (void *)(intptr_t)i)) return 1;
    for (int r = 0; r < 10; ++r) {
        uint64_t start = now();
        for (int repeat = 0; repeat < 16; ++repeat) {
            for (int a = 0; a < AREAS; ++a) {
                if (threads == 1) {
                    evaluate(&data[a], 0, BLOCKS, output+a*WINDOWS);
                } else {
                    pthread_mutex_lock(&lock);
                    region = a;
                    active = threads;
                    ++epoch;
                    pthread_cond_broadcast(&begin);
                    while (active > 0) pthread_cond_wait(&end, &lock);
                    pthread_mutex_unlock(&lock);
                }
            }
            __asm__ volatile("" ::: "memory");
        }
        uint64_t elapsed = now() - start;
        double sum = 0;
        for (int i = 0; i < AREAS * WINDOWS; ++i)
            for (int j = 0; j < LEVELS; ++j) sum += output[i][j];
        if (r) printf("%llu %.17g\n", (unsigned long long)elapsed, sum);
    }
    if (threads > 1)
        for (int i = 0; i < threads; ++i) pthread_join(pool[i], NULL);
    FILE *out = fopen(argv[3], "wb");
    if (!out || fwrite(output, sizeof(output), 1, out) != 1 || fclose(out)) return 1;
    return 0;
}
