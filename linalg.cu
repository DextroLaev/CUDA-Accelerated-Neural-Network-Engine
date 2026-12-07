#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#define TILE 16
#define THREADS 256

int blocks(int n) {
    return (n + THREADS - 1) / THREADS;
}

float* gpu_alloc(int n) {
    float* p;
    cudaMalloc((void**)&p, n * sizeof(float));
    return p;
}

void copy_to_gpu(float* dst, const float* src, int n) {
    cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice);
}

void copy_to_cpu(float* dst, const float* src, int n) {
    cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost);
}

__global__ void fill_kernel(float* p, int n, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

void fill(float* p, int n, float v) {
    fill_kernel<<<blocks(n), THREADS>>>(p, n, v);
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int t = 0; t < K; t += TILE) {
        if (row < M && t + tx < K) As[ty][tx] = A[row * K + t + tx];
        else As[ty][tx] = 0.0f;

        if (col < N && t + ty < K) Bs[ty][tx] = B[(t + ty) * N + col];
        else Bs[ty][tx] = 0.0f;

        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = sum;
}

void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_kernel<<<grid, threads>>>(A, B, C, M, N, K);
}

__global__ void transpose_kernel(const float* in, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        int r = i / cols;
        int c = i % cols;
        out[c * rows + r] = in[i];
    }
}

void transpose(const float* in, float* out, int rows, int cols) {
    transpose_kernel<<<blocks(rows * cols), THREADS>>>(in, out, rows, cols);
}

__global__ void colsum_kernel(const float* X, float* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        float s = 0.0f;
        for (int r = 0; r < rows; r++) s += X[r * cols + c];
        out[c] = s;
    }
}

void colsum(const float* X, float* out, int rows, int cols) {
    colsum_kernel<<<blocks(cols), THREADS>>>(X, out, rows, cols);
}

__global__ void sgd_kernel(float* w, const float* g, int n, float lr, float wd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = w[i] - lr * (g[i] + wd * w[i]);
}

void sgd(float* w, const float* g, int n, float lr, float wd) {
    sgd_kernel<<<blocks(n), THREADS>>>(w, g, n, lr, wd);
}