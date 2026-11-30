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
 * Unblocked OpenMP matrix multiplication.
 * Each thread owns distinct output rows, so there are no write conflicts.
 * All matrix elements are 32-bit unsigned integers. This gives defined,
 * repeatable modulo-2^32 arithmetic even when a dot product exceeds INT_MAX.
 */
static void matmul_openmp(const uint32_t *A, const uint32_t *B,
                          uint32_t *C, int n, int num_threads)
{
    #pragma omp parallel for num_threads(num_threads) schedule(static)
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

static int parse_positive_int(const char *text, int *value)
{
    char *end = NULL;
    errno = 0;
    long parsed = strtol(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0' || parsed < 1 || parsed > 256) {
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
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <thread_count> [--verify]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int num_threads = 0;
    if (!parse_positive_int(argv[1], &num_threads)) {
        fprintf(stderr, "Thread count must be an integer between 1 and 256.\n");
        return EXIT_FAILURE;
    }

    int verify = 0;
    if (argc == 3) {
        if (strcmp(argv[2], "--verify") != 0) {
            fprintf(stderr, "Unknown option: %s\n", argv[2]);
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

    /* Keep the handout's seed and rand()-based input initialization. */
    srand(10);
    for (size_t i = 0; i < elements; ++i) {
        A[i] = (uint32_t)rand();
        B[i] = (uint32_t)rand();
    }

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

    matmul_openmp(A, B, C, N, num_threads);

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
