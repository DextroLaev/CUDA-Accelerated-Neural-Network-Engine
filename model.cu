#pragma once
#include "activations.cu"

#define MAX_LAYERS 16

typedef struct {
    int L;
    int sizes[MAX_LAYERS + 1];
    int act;
    int cap;

    float* W[MAX_LAYERS];
    float* b[MAX_LAYERS];
    float* dW[MAX_LAYERS];
    float* db[MAX_LAYERS];

    float* Z[MAX_LAYERS];
    float* H[MAX_LAYERS];
    float* D[MAX_LAYERS];
    float* P;
    float* tmp;

    float* loss_sum;
    int* correct;
} MLP;

void init_weights(MLP* m) {
    for (int l = 0; l < m->L; l++) {
        int in = m->sizes[l];
        int out = m->sizes[l + 1];
        float lim = sqrtf(6.0f / (in + out));
        float* h = (float*)malloc(in * out * sizeof(float));
        for (int i = 0; i < in * out; i++)
            h[i] = ((float)rand() / RAND_MAX * 2.0f - 1.0f) * lim;
        copy_to_gpu(m->W[l], h, in * out);
        free(h);
        fill(m->b[l], out, 0.0f);
    }
}

void mlp_init(MLP* m, const int* sizes, int L, int act, int cap) {
    m->L = L;
    m->act = act;
    m->cap = cap;
    for (int i = 0; i <= L; i++) m->sizes[i] = sizes[i];

    int tmp_size = 0;
    for (int l = 0; l < L; l++) {
        int in = sizes[l];
        int out = sizes[l + 1];

        m->W[l] = gpu_alloc(in * out);
        m->b[l] = gpu_alloc(out);
        m->dW[l] = gpu_alloc(in * out);
        m->db[l] = gpu_alloc(out);
        m->Z[l] = gpu_alloc(cap * out);
        m->H[l] = gpu_alloc(cap * out);
        m->D[l] = gpu_alloc(cap * out);

        if (cap * in > tmp_size) tmp_size = cap * in;
        if (in * out > tmp_size) tmp_size = in * out;
    }
    m->P = gpu_alloc(cap * sizes[L]);
    m->tmp = gpu_alloc(tmp_size);
    m->loss_sum = gpu_alloc(1);
    cudaMalloc((void**)&m->correct, sizeof(int));

    init_weights(m);
}

void mlp_free(MLP* m) {
    for (int l = 0; l < m->L; l++) {
        cudaFree(m->W[l]);
        cudaFree(m->b[l]);
        cudaFree(m->dW[l]);
        cudaFree(m->db[l]);
        cudaFree(m->Z[l]);
        cudaFree(m->H[l]);
        cudaFree(m->D[l]);
    }
    cudaFree(m->P);
    cudaFree(m->tmp);
    cudaFree(m->loss_sum);
    cudaFree(m->correct);
}

void forward(MLP* m, const float* X, int n) {
    const float* in = X;
    for (int l = 0; l < m->L; l++) {
        int k = m->sizes[l];
        int out = m->sizes[l + 1];

        matmul(in, m->W[l], m->Z[l], n, out, k);

        if (l < m->L - 1) {
            forward_act(m->Z[l], m->b[l], m->H[l], n, out, m->act);
            in = m->H[l];
        } else {
            softmax(m->Z[l], m->b[l], m->P, n, out);
        }
    }
}