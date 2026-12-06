// CS 465 project - CUDA thread
// Naive vs. shared-memory tiled matrix multiplication, sweeping block/tile size.
// Build: nvcc -O2 -arch=native matmul_cuda.cu -o matmul_cuda     (or -arch=sm_XX for your GPU)
// Run:   ./matmul_cuda

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define MAT_N 1024
#define REPS 10          // timed repetitions per configuration (average reported)
#define VAL_MOD 10       // inputs = rand() % VAL_MOD; keeps float sums exact. Confirm choice with instructor.

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// ---------- kernels ----------
__global__ void matmul_naive(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float s = 0.0f;
        for (int k = 0; k < n; k++) s += A[row * n + k] * B[k * n + col];
        C[row * n + col] = s;
    }
}

template <int T>
__global__ void matmul_tiled(const float *A, const float *B, float *C, int n) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty;
    int col = blockIdx.x * T + tx;
    float s = 0.0f;
    for (int t = 0; t < (n + T - 1) / T; t++) {
        int aCol = t * T + tx;
        int bRow = t * T + ty;
        As[ty][tx] = (row < n && aCol < n) ? A[row * n + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < n && col < n) ? B[bRow * n + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) s += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = s;
}

// ---------- launch helpers ----------
static void launch_naive(int T, const float *dA, const float *dB, float *dC) {
    dim3 block(T, T), grid((MAT_N + T - 1) / T, (MAT_N + T - 1) / T);
    matmul_naive<<<grid, block>>>(dA, dB, dC, MAT_N);
}

template <int T>
static void launch_tiled(const float *dA, const float *dB, float *dC) {
    dim3 block(T, T), grid((MAT_N + T - 1) / T, (MAT_N + T - 1) / T);
    matmul_tiled<T><<<grid, block>>>(dA, dB, dC, MAT_N);
}

static void launch(int tiled, int T, const float *dA, const float *dB, float *dC) {
    if (!tiled) { launch_naive(T, dA, dB, dC); return; }
    switch (T) {
        case 4:  launch_tiled<4>(dA, dB, dC);  break;
        case 8:  launch_tiled<8>(dA, dB, dC);  break;
        case 12: launch_tiled<12>(dA, dB, dC); break;
        case 16: launch_tiled<16>(dA, dB, dC); break;
        case 20: launch_tiled<20>(dA, dB, dC); break;
        case 24: launch_tiled<24>(dA, dB, dC); break;
        case 28: launch_tiled<28>(dA, dB, dC); break;
        case 32: launch_tiled<32>(dA, dB, dC); break;
    }
}

#ifdef _WIN32
#include <windows.h>
// Windows has no clock_gettime; QueryPerformanceCounter is the equivalent high-resolution timer.
static double now_ms(void) {
    LARGE_INTEGER freq, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e3 / (double)freq.QuadPart;
}
#else
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
#endif

int main(void) {
    size_t bytes = (size_t)MAT_N * MAT_N * sizeof(float);
    float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes);
    float *C = (float *)malloc(bytes), *Cref = (float *)malloc(bytes);

    // Initialization (not timed). Seed 10 as the handout requires.
    srand(10);
    for (int i = 0; i < MAT_N * MAT_N; i++) A[i] = (float)(rand() % VAL_MOD);
    for (int i = 0; i < MAT_N * MAT_N; i++) B[i] = (float)(rand() % VAL_MOD);

    // CPU reference (same loop order as the handout kernel)
    for (int i = 0; i < MAT_N; i++)
        for (int j = 0; j < MAT_N; j++) {
            float s = 0.0f;
            for (int k = 0; k < MAT_N; k++) s += A[i * MAT_N + k] * B[k * MAT_N + j];
            Cref[i * MAT_N + j] = s;
        }

    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s (sm_%d%d)\n", p.name, p.major, p.minor);
    printf("%-8s %-6s %-12s %s\n", "kernel", "size", "avg_ms", "check");

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes));
    CHECK(cudaMalloc(&dB, bytes));
    CHECK(cudaMalloc(&dC, bytes));
    CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    int sizes[] = {4, 8, 12, 16, 20, 24, 28, 32};
    int nsizes = sizeof(sizes) / sizeof(sizes[0]);
    for (int tiled = 0; tiled <= 1; tiled++) {
        for (int s = 0; s < nsizes; s++) {
            int T = sizes[s];

            // warm-up (excluded from timing)
            launch(tiled, T, dA, dB, dC);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());

            // timed: start just before the kernel call, end just after it finishes
            double total = 0.0;
            for (int r = 0; r < REPS; r++) {
                double t0 = now_ms();
                launch(tiled, T, dA, dB, dC);
                CHECK(cudaDeviceSynchronize());   // kernel launches are async; must wait
                total += now_ms() - t0;
            }

            CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
            int ok = 1;
            for (int i = 0; i < MAT_N * MAT_N; i++)
                if (fabsf(C[i] - Cref[i]) > 1e-3f * fmaxf(1.0f, fabsf(Cref[i]))) { ok = 0; break; }

            printf("%-8s %-6d %-12.4f %s\n", tiled ? "tiled" : "naive", T, total / REPS,
                   ok ? "PASS" : "FAIL");
        }
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(C); free(Cref);
    return 0;
}
