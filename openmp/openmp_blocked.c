#define _POSIX_C_SOURCE 199309L

#include <errno.h>
#include <inttypes.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef N
#define N 1024
#endif

#if N < 1
#error "N must be a positive integer"
#endif

/*
 * Blocked OpenMP matrix multiplication.
 * The (ii, jj) output tile is assigned to one thread. That thread processes
 * every kk tile for that output tile, so no two threads update the same C cell.
 * The inner i-k-j order reuses A[i][k] and traverses rows of B and C contiguously.
 * Matrix elements use defined modulo-2^32 unsigned integer arithmetic.
 */
static void matmul_openmp_blocked(const uint32_t *A, const uint32_t *B,
                                  uint32_t *C, int n, int num_threads,
                                  int block_size)
{
    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
    for (int ii = 0; ii < n; ii += block_size) {
        for (int jj = 0; jj < n; jj += block_size) {
            const int i_end = (ii + block_size < n) ? ii + block_size : n;
            const int j_end = (jj + block_size < n) ? jj + block_size : n;

            /* Accumulate all K blocks into this thread's C tile. */
            for (int kk = 0; kk < n; kk += block_size) {
                const int k_end = (kk + block_size < n) ? kk + block_size : n;

                for (int i = ii; i < i_end; ++i) {
                    const size_t row_i = (size_t)i * (size_t)n;

                    for (int k = kk; k < k_end; ++k) {
                        const uint32_t a_value = A[row_i + (size_t)k];
                        const size_t row_k = (size_t)k * (size_t)n;

                        for (int j = jj; j < j_end; ++j) {
                            C[row_i + (size_t)j] +=
                                a_value * B[row_k + (size_t)j];
                        }
                    }
                }
            }
        }
    }
}

/* Sequential reference implementation used only when --verify is supplied. */
static void matmul_reference(const uint32_t *A, const uint32_t *B,
                             uint32_t *C, int n)
{
    for (int i = 0; i < n; ++i) {
        const size_t row_i = (size_t)i * (size_t)n;

        for (int j = 0; j < n; ++j) {
            uint32_t sum = 0;

            for (int k = 0; k < n; ++k) {
                sum += A[row_i + (size_t)k]
                     * B[(size_t)k * (size_t)n + (size_t)j];
            }

            C[row_i + (size_t)j] = sum;
        }
    }
}

static int parse_positive_int(const char *text, int maximum, int *value)
{
    char *end = NULL;
    errno = 0;
    long parsed = strtol(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0'
        || parsed < 1 || parsed > maximum) {
        return 0;
    }

    *value = (int)parsed;
    return 1;
}

static double elapsed_seconds(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec)
         + (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
}

static uint64_t calculate_checksum(const uint32_t *C, size_t elements)
{
    uint64_t checksum = 0;

    for (size_t i = 0; i < elements; ++i) {
        checksum += C[i];
    }

    return checksum;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 4) {
        fprintf(stderr,
                "Usage: %s <thread_count> <block_size> [--verify]\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    int num_threads = 0;
    int block_size = 0;
    if (!parse_positive_int(argv[1], 256, &num_threads)) {
        fprintf(stderr, "Thread count must be an integer between 1 and 256.\n");
        return EXIT_FAILURE;
    }
    if (!parse_positive_int(argv[2], N, &block_size)) {
        fprintf(stderr, "Block size must be an integer between 1 and %d.\n", N);
        return EXIT_FAILURE;
    }

    int verify = 0;
    if (argc == 4) {
        if (strcmp(argv[3], "--verify") != 0) {
            fprintf(stderr, "Unknown option: %s\n", argv[3]);
            return EXIT_FAILURE;
        }
        verify = 1;
    }

    if ((size_t)N > SIZE_MAX / (size_t)N) {
        fprintf(stderr, "Matrix dimensions are too large.\n");
        return EXIT_FAILURE;
    }

    const size_t elements = (size_t)N * (size_t)N;
    if (elements > SIZE_MAX / sizeof(uint32_t)) {
        fprintf(stderr, "Matrix allocation size is too large.\n");
        return EXIT_FAILURE;
    }

    uint32_t *A = malloc(elements * sizeof(*A));
    uint32_t *B = malloc(elements * sizeof(*B));
    uint32_t *C = malloc(elements * sizeof(*C));
    uint32_t *reference = verify ? malloc(elements * sizeof(*reference)) : NULL;

    if (A == NULL || B == NULL || C == NULL || (verify && reference == NULL)) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(A);
        free(B);
        free(C);
        free(reference);
        return EXIT_FAILURE;
    }

    /* Match the unblocked program and the handout's seed/rand initialization. */
    srand(10);
    for (size_t i = 0; i < elements; ++i) {
        A[i] = (uint32_t)rand();
        B[i] = (uint32_t)rand();
    }

    /* C must start at zero because the blocked kernel accumulates into it. */
    memset(C, 0, elements * sizeof(*C));

    omp_set_dynamic(0);

    struct timespec start;
    struct timespec end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        perror("clock_gettime");
        free(A);
        free(B);
        free(C);
        free(reference);
        return EXIT_FAILURE;
    }

    matmul_openmp_blocked(A, B, C, N, num_threads, block_size);

    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
        perror("clock_gettime");
        free(A);
        free(B);
        free(C);
        free(reference);
        return EXIT_FAILURE;
    }

    printf("Matrix size: %d x %d\n", N, N);
    printf("Data type: 32-bit unsigned integer\n");
    printf("Threads: %d\n", num_threads);
    printf("Block size: %d\n", block_size);
    printf("Execution time: %.6f seconds\n", elapsed_seconds(start, end));
    printf("Checksum: %" PRIu64 "\n", calculate_checksum(C, elements));

    if (verify) {
        matmul_reference(A, B, reference, N);

        size_t mismatches = 0;
        for (size_t i = 0; i < elements; ++i) {
            if (C[i] != reference[i]) {
                ++mismatches;
            }
        }

        printf("Reference validation: %s (%zu mismatches)\n",
               mismatches == 0 ? "PASS" : "FAIL", mismatches);

        if (mismatches != 0) {
            free(A);
            free(B);
            free(C);
            free(reference);
            return 2;
        }
    }

    free(A);
    free(B);
    free(C);
    free(reference);
    return EXIT_SUCCESS;
}
