#include "train.cu"

int fails = 0;

void check(const char* name, int ok) {
    printf("%-36s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}

float max_diff(const float* a, const float* b, int n) {
    float d = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = fabsf(a[i] - b[i]);
        if (x > d) d = x;
    }
    return d;
}

void make_values(float* v, int n, float seed) {
    for (int i = 0; i < n; i++) v[i] = sinf(seed + 0.37f * i);
}

void test_matmul() {
    int M = 37, N = 29, K = 53;
    float a[37 * 53], b[53 * 29], ref[37 * 29], got[37 * 29];
    make_values(a, M * K, 1.0f);
    make_values(b, K * N, 2.0f);

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += a[i * K + k] * b[k * N + j];
            ref[i * N + j] = s;
        }

    float* da = gpu_alloc(M * K);
    float* db = gpu_alloc(K * N);
    float* dc = gpu_alloc(M * N);
    copy_to_gpu(da, a, M * K);
    copy_to_gpu(db, b, K * N);
    matmul(da, db, dc, M, N, K);
    copy_to_cpu(got, dc, M * N);
    check("matmul", max_diff(got, ref, M * N) < 1e-3f);

    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
}

void test_transpose() {
    int R = 7, C = 5;
    float a[35], ref[35], got[35];
    make_values(a, R * C, 3.0f);
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) ref[c * R + r] = a[r * C + c];

    float* da = gpu_alloc(R * C);
    float* dt = gpu_alloc(R * C);
    copy_to_gpu(da, a, R * C);
    transpose(da, dt, R, C);
    copy_to_cpu(got, dt, R * C);
    check("transpose", max_diff(got, ref, R * C) == 0.0f);

    cudaFree(da);
    cudaFree(dt);
}

void test_colsum() {
    int R = 300, C = 17;
    float x[300 * 17], ref[17] = {0}, got[17];
    make_values(x, R * C, 4.0f);
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) ref[c] += x[r * C + c];

    float* dx = gpu_alloc(R * C);
    float* dout = gpu_alloc(C);
    copy_to_gpu(dx, x, R * C);
    colsum(dx, dout, R, C);
    copy_to_cpu(got, dout, C);
    check("colsum", max_diff(got, ref, C) < 1e-3f);

    cudaFree(dx);
    cudaFree(dout);
}

void test_softmax() {
    int R = 5, C = 10;
    float z[50], b[10], ref[50], got[50];
    make_values(z, R * C, 5.0f);
    make_values(b, C, 6.0f);

    for (int r = 0; r < R; r++) {
        float mx = -1e30f, s = 0.0f;
        for (int c = 0; c < C; c++) if (z[r * C + c] + b[c] > mx) mx = z[r * C + c] + b[c];
        for (int c = 0; c < C; c++) s += expf(z[r * C + c] + b[c] - mx);
        for (int c = 0; c < C; c++) ref[r * C + c] = expf(z[r * C + c] + b[c] - mx) / s;
    }

    float* dz = gpu_alloc(R * C);
    float* db = gpu_alloc(C);
    float* dp = gpu_alloc(R * C);
    copy_to_gpu(dz, z, R * C);
    copy_to_gpu(db, b, C);
    softmax(dz, db, dp, R, C);
    copy_to_cpu(got, dp, R * C);
    check("softmax", max_diff(got, ref, R * C) < 1e-5f);

    cudaFree(dz);
    cudaFree(db);
    cudaFree(dp);
}

double cpu_loss(MLP* m, float* X, float* t, int n, int loss) {
    float p[16];
    forward(m, X, n);
    copy_to_cpu(p, m->P, n * 4);

    double l = 0.0;
    for (int i = 0; i < n * 4; i++) {
        if (loss == CROSS_ENTROPY) l -= t[i] * log(p[i]);
        else l += 0.5 * (p[i] - t[i]) * (p[i] - t[i]);
    }
    return l;
}

void gradcheck(int act, int loss, const char* name) {
    int sizes[] = {7, 6, 5, 4};
    int n = 4;

    MLP m;
    mlp_init(&m, sizes, 3, act, n);

    float w[64], g[64];
    for (int l = 0; l < 3; l++) {
        int cnt = sizes[l] * sizes[l + 1];
        make_values(w, cnt, 1.0f + l);
        for (int i = 0; i < cnt; i++) w[i] *= 0.5f;
        copy_to_gpu(m.W[l], w, cnt);
    }

    float x[28], t[16] = {0};
    make_values(x, 28, 9.0f);
    for (int i = 0; i < n; i++) t[i * 4 + i] = 1.0f;

    float* dx = gpu_alloc(28);
    float* dt = gpu_alloc(16);
    copy_to_gpu(dx, x, 28);
    copy_to_gpu(dt, t, 16);

    forward(&m, dx, n);
    backward(&m, dx, dt, n, loss);

    float eps = 1e-2f;
    float worst = 0.0f;

    for (int l = 0; l < 3; l++) {
        for (int which = 0; which < 2; which++) {
            float* p = which == 0 ? m.W[l] : m.b[l];
            float* grad = which == 0 ? m.dW[l] : m.db[l];
            int cnt = which == 0 ? sizes[l] * sizes[l + 1] : sizes[l + 1];

            copy_to_cpu(w, p, cnt);
            copy_to_cpu(g, grad, cnt);

            for (int i = 0; i < cnt; i++) {
                float old = w[i];

                w[i] = old + eps;
                copy_to_gpu(p, w, cnt);
                double lp = cpu_loss(&m, dx, t, n, loss);

                w[i] = old - eps;
                copy_to_gpu(p, w, cnt);
                double lm = cpu_loss(&m, dx, t, n, loss);

                w[i] = old;
                copy_to_gpu(p, w, cnt);

                float num = (float)((lp - lm) / (2 * eps));
                float denom = fabsf(num) + fabsf(g[i]);
                if (denom < 1e-2f) denom = 1e-2f;
                float rel = fabsf(num - g[i]) / denom;
                if (rel > worst) worst = rel;
            }
        }
    }

    char buf[80];
    sprintf(buf, "gradcheck %s (err %.1e)", name, worst);
    check(buf, worst < 5e-2f);

    cudaFree(dx);
    cudaFree(dt);
    mlp_free(&m);
}

int main() {
    test_matmul();
    test_transpose();
    test_colsum();
    test_softmax();

    gradcheck(IDENTITY, CROSS_ENTROPY, "identity + ce");
    gradcheck(SIGMOID, CROSS_ENTROPY, "sigmoid + ce");
    gradcheck(TANH, CROSS_ENTROPY, "tanh + ce");
    gradcheck(RELU, CROSS_ENTROPY, "ReLU + ce");
    gradcheck(IDENTITY, MSE, "identity + mse");
    gradcheck(SIGMOID, MSE, "sigmoid + mse");
    gradcheck(TANH, MSE, "tanh + mse");
    gradcheck(RELU, MSE, "ReLU + mse");

    printf("\n%d failed\n", fails);
    return fails;
}