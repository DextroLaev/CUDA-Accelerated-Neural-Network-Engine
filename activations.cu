#pragma once
#include "linalg.cu"

enum { IDENTITY, SIGMOID, TANH, RELU };

int parse_act(const char* s) {
    if (strcmp(s, "identity") == 0) return IDENTITY;
    if (strcmp(s, "sigmoid") == 0) return SIGMOID;
    if (strcmp(s, "tanh") == 0) return TANH;
    if (strcmp(s, "ReLU") == 0) return RELU;
    printf("unknown activation %s, use identity, sigmoid, tanh or ReLU\n", s);
    exit(1);
}

__device__ float activate(float x, int act) {
    if (act == SIGMOID) return 1.0f / (1.0f + expf(-x));
    if (act == TANH) return tanhf(x);
    if (act == RELU) return x > 0.0f ? x : 0.0f;
    return x;
}

__device__ float activate_grad(float x, int act) {
    if (act == SIGMOID) {
        float s = 1.0f / (1.0f + expf(-x));
        return s * (1.0f - s);
    }
    if (act == TANH) {
        float t = tanhf(x);
        return 1.0f - t * t;
    }
    if (act == RELU) return x > 0.0f ? 1.0f : 0.0f;
    return 1.0f;
}

__global__ void forward_act_kernel(float* Z, const float* b, float* H, int rows, int cols, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        float z = Z[i] + b[i % cols];
        float h = activate(z, act);
        if (h > 50.0f) h = 50.0f;
        if (h < -50.0f) h = -50.0f;
        Z[i] = z;
        H[i] = h;
    }
}

__global__ void softmax_kernel(float* Z, const float* b, float* P, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    float* z = Z + r * cols;
    float* p = P + r * cols;

    float mx = -1e30f;
    for (int j = 0; j < cols; j++) {
        z[j] = z[j] + b[j];
        if (z[j] > mx) mx = z[j];
    }

    float sum = 0.0f;
    for (int j = 0; j < cols; j++) {
        p[j] = expf(z[j] - mx);
        sum += p[j];
    }
    for (int j = 0; j < cols; j++) p[j] /= sum;
}

__global__ void backward_act_kernel(float* D, const float* Z, int n, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) D[i] = D[i] * activate_grad(Z[i], act);
}

void forward_act(float* Z, const float* b, float* H, int rows, int cols, int act) {
    forward_act_kernel<<<blocks(rows * cols), THREADS>>>(Z, b, H, rows, cols, act);
}

void softmax(float* Z, const float* b, float* P, int rows, int cols) {
    softmax_kernel<<<blocks(rows), THREADS>>>(Z, b, P, rows, cols);
}

void backward_act(float* D, const float* Z, int n, int act) {
    backward_act_kernel<<<blocks(n), THREADS>>>(D, Z, n, act);
}