/*
 *  Name: Aditya Patadiya
 *  Class: CS 465 - Computer Systems Architecture
 *  Code: Q2.2 - POSIX threads WITH blocking/tiling
 */
 
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define ROWS 1024
#define COLS 1024

int **A, **B, **C;

typedef struct {
    int start_row;      /* first row of this thread's band (inclusive) */
    int end_row;        /* last row of this thread's band (exclusive)  */
    int block;          /* tile size                                   */
} ThreadArg;

static int min_int(int a, int b) { return a < b ? a : b; }

/* Blocked (tiled) worker. Same arithmetic as the naive kernel, reordered. */
void *matmul_blocked_worker(void *arg) {
    ThreadArg *t = (ThreadArg *)arg;
    const int bs = t->block;

    for (int ii = t->start_row; ii < t->end_row; ii += bs) {
        const int i_max = min_int(ii + bs, t->end_row);

        /* Zero this band's rows of C before accumulating over k-tiles.
           Each thread only touches its own rows, so this is race free. */
        for (int i = ii; i < i_max; i++)
            for (int j = 0; j < COLS; j++)
                C[i][j] = 0;

        for (int jj = 0; jj < COLS; jj += bs) {
            const int j_max = min_int(jj + bs, COLS);

            for (int kk = 0; kk < COLS; kk += bs) {
                const int k_max = min_int(kk + bs, COLS);

                for (int i = ii; i < i_max; i++) {
                    for (int j = jj; j < j_max; j++) {
                        int sum = C[i][j];
                        for (int k = kk; k < k_max; k++) {
                            sum += A[i][k] * B[k][j];
                        }
                        C[i][j] = sum;
                    }
                }
            }
        }
    }
    pthread_exit(NULL);
}

/* Single threaded, untiled reference - the kernel from the project spec. */
static void matmul_reference(int **R) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            R[i][j] = 0;
            for (int k = 0; k < COLS; k++) {
                R[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

static int **alloc_matrix(void) {
    int **m = (int **)malloc(ROWS * sizeof(int *));
    if (!m) return NULL;
    for (int i = 0; i < ROWS; i++) {
        m[i] = (int *)malloc(COLS * sizeof(int));
        if (!m[i]) return NULL;
    }
    return m;
}

static void free_matrix(int **m) {
    if (!m) return;
    for (int i = 0; i < ROWS; i++) free(m[i]);
    free(m);
}

int main(int argc, char *argv[]) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "Usage: %s <num_threads> <block_size> [--verify]\n", argv[0]);
        return 1;
    }

    int num_threads = atoi(argv[1]);
    int block_size  = atoi(argv[2]);
    int verify = (argc == 4 && strcmp(argv[3], "--verify") == 0);

    if (argc == 4 && !verify) {
        fprintf(stderr, "Unknown option: %s\n", argv[3]);
        return 1;
    }
    if (num_threads <= 0 || num_threads > ROWS) {
        fprintf(stderr, "num_threads must be between 1 and %d.\n", ROWS);
        return 1;
    }
    if (block_size <= 0 || block_size > COLS) {
        fprintf(stderr, "block_size must be between 1 and %d.\n", COLS);
        return 1;
    }

    A = alloc_matrix();
    B = alloc_matrix();
    C = alloc_matrix();
    int **reference = verify ? alloc_matrix() : NULL;
    if (!A || !B || !C || (verify && !reference)) {
        fprintf(stderr, "Memory allocation failed.\n");
        free_matrix(A); free_matrix(B); free_matrix(C); free_matrix(reference);
        return 1;
    }

    /* Identical initialization to Q2.1 so both programs see the same inputs. */
    srand(10);
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            A[i][j] = rand();
            B[i][j] = rand();
        }
    }

    pthread_t threads[num_threads];
    ThreadArg t_args[num_threads];

    /* Balanced row split: the first (ROWS % num_threads) threads get one
       extra row, so no single thread becomes the straggler. */
    int base      = ROWS / num_threads;
    int remainder = ROWS % num_threads;
    int next_row  = 0;
    for (int i = 0; i < num_threads; i++) {
        t_args[i].start_row = next_row;
        next_row += base + (i < remainder ? 1 : 0);
        t_args[i].end_row = next_row;
        t_args[i].block   = block_size;
    }

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (int i = 0; i < num_threads; i++) {
        if (pthread_create(&threads[i], NULL, matmul_blocked_worker,
                           (void *)&t_args[i]) != 0) {
            fprintf(stderr, "pthread_create failed for thread %d.\n", i);
            return 1;
        }
    }
    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }

    clock_gettime(CLOCK_MONOTONIC, &end);

    double time_taken = (end.tv_sec - start.tv_sec)
                      + (end.tv_nsec - start.tv_nsec) * 1e-9;

    /* Checksum of C, so results across runs/configs can be compared quickly. */
    long long checksum = 0;
    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++)
            checksum += C[i][j];

    /* "threads, block, time, checksum" - easy to append straight into a CSV. */
    printf("%d, %d, %f, %lld\n", num_threads, block_size, time_taken, checksum);

    if (verify) {
        matmul_reference(reference);
        long mismatches = 0;
        for (int i = 0; i < ROWS; i++)
            for (int j = 0; j < COLS; j++)
                if (C[i][j] != reference[i][j]) mismatches++;
        printf("Reference validation: %s (%ld mismatches)\n",
               mismatches == 0 ? "PASS" : "FAIL", mismatches);
        free_matrix(reference);
        if (mismatches != 0) {
            free_matrix(A); free_matrix(B); free_matrix(C);
            return 2;
        }
    }

    free_matrix(A); free_matrix(B); free_matrix(C);
    return 0;
}
