#pragma once
#include "model.cu"

enum { CROSS_ENTROPY, MSE };

int parse_loss(const char* s) {
    if (strcmp(s, "cross_entropy") == 0) return CROSS_ENTROPY;
    if (strcmp(s, "mean_squared_error") == 0) return MSE;
    printf("unknown loss %s, use cross_entropy or mean_squared_error\n", s);
    exit(1);
}

__global__ void output_error_kernel(const float* P, const float* T, float* E, int rows, int cols, int loss) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const float* p = P + r * cols;
    const float* t = T + r * cols;
    float* e = E + r * cols;

    if (loss == CROSS_ENTROPY) {
        for (int j = 0; j < cols; j++) e[j] = p[j] - t[j];
    } else {
        float dot = 0.0f;
        for (int j = 0; j < cols; j++) dot += (p[j] - t[j]) * p[j];
        for (int j = 0; j < cols; j++) e[j] = p[j] * ((p[j] - t[j]) - dot);
    }
}

__global__ void loss_acc_kernel(const float* P, const float* T, int rows, int cols, int loss, float* loss_sum, int* correct) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const float* p = P + r * cols;
    const float* t = T + r * cols;
    float l = 0.0f;
    int pred = 0, label = 0;

    for (int j = 0; j < cols; j++) {
        if (p[j] > p[pred]) pred = j;
        if (t[j] > t[label]) label = j;

        if (loss == CROSS_ENTROPY) {
            float q = fminf(fmaxf(p[j], 1e-15f), 1.0f - 1e-15f);
            l -= t[j] * logf(q);
        } else {
            l += (p[j] - t[j]) * (p[j] - t[j]);
        }
    }

    atomicAdd(loss_sum, l);
    if (pred == label) atomicAdd(correct, 1);
}

void reset_metrics(MLP* m) {
    cudaMemset(m->loss_sum, 0, sizeof(float));
    cudaMemset(m->correct, 0, sizeof(int));
}

void add_metrics(MLP* m, const float* T, int n, int loss) {
    int out = m->sizes[m->L];
    loss_acc_kernel<<<blocks(n), THREADS>>>(m->P, T, n, out, loss, m->loss_sum, m->correct);
}

void read_metrics(MLP* m, int n, int loss, float* l, float* acc) {
    float s;
    int c;
    cudaMemcpy(&s, m->loss_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&c, m->correct, sizeof(int), cudaMemcpyDeviceToHost);

    if (loss == CROSS_ENTROPY) *l = s / n;
    else *l = s / (n * m->sizes[m->L]);
    *acc = (float)c / n;
}

void backward(MLP* m, const float* X, const float* T, int n, int loss) {
    int L = m->L;
    output_error_kernel<<<blocks(n), THREADS>>>(m->P, T, m->D[L - 1], n, m->sizes[L], loss);

    for (int l = L - 1; l >= 0; l--) {
        int k = m->sizes[l];
        int o = m->sizes[l + 1];
        const float* in = (l == 0) ? X : m->H[l - 1];

        transpose(in, m->tmp, n, k);
        matmul(m->tmp, m->D[l], m->dW[l], k, o, n);
        colsum(m->D[l], m->db[l], n, o);

        if (l > 0) {
            transpose(m->W[l], m->tmp, k, o);
            matmul(m->D[l], m->tmp, m->D[l - 1], n, k, o);
            backward_act(m->D[l - 1], m->Z[l - 1], n * k, m->act);
        }
    }
}

void update(MLP* m, float lr, float wd) {
    for (int l = 0; l < m->L; l++) {
        int k = m->sizes[l];
        int o = m->sizes[l + 1];
        sgd(m->W[l], m->dW[l], k * o, lr, wd);
        sgd(m->b[l], m->db[l], o, lr, 0.0f);
    }
}