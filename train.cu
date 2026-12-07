#pragma once
#include "backprop.cu"

#define IMG 784
#define CLASSES 10
#define N_TRAIN 60000
#define N_TEST 10000
#define N_VAL 6000

typedef struct {
    float* X;
    float* T;
    int n;
} Data;

unsigned char* read_file(const char* dir, const char* name, int header, int size) {
    char path[512];
    sprintf(path, "%s/%s", dir, name);

    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        printf("can't open %s\n", path);
        exit(1);
    }

    unsigned char* buf = (unsigned char*)malloc(size);
    fseek(f, header, SEEK_SET);
    if (fread(buf, 1, size, f) != (size_t)size) {
        printf("couldn't read %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

Data make_data(const unsigned char* img, const unsigned char* lab, int start, int n) {
    float* x = (float*)malloc(n * IMG * sizeof(float));
    float* t = (float*)calloc(n * CLASSES, sizeof(float));

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < IMG; j++) x[i * IMG + j] = img[(start + i) * IMG + j] / 255.0f;
        t[i * CLASSES + lab[start + i]] = 1.0f;
    }

    Data d;
    d.n = n;
    d.X = gpu_alloc(n * IMG);
    d.T = gpu_alloc(n * CLASSES);
    copy_to_gpu(d.X, x, n * IMG);
    copy_to_gpu(d.T, t, n * CLASSES);

    free(x);
    free(t);
    return d;
}

void load_mnist(const char* dir, Data* train, Data* val, Data* test) {
    unsigned char* xtr = read_file(dir, "train-images.idx3-ubyte", 16, N_TRAIN * IMG);
    unsigned char* ytr = read_file(dir, "train-labels.idx1-ubyte", 8, N_TRAIN);
    unsigned char* xte = read_file(dir, "t10k-images.idx3-ubyte", 16, N_TEST * IMG);
    unsigned char* yte = read_file(dir, "t10k-labels.idx1-ubyte", 8, N_TEST);

    *train = make_data(xtr, ytr, 0, N_TRAIN - N_VAL);
    *val = make_data(xtr, ytr, N_TRAIN - N_VAL, N_VAL);
    *test = make_data(xte, yte, 0, N_TEST);

    free(xtr);
    free(ytr);
    free(xte);
    free(yte);
}

void free_data(Data* d) {
    cudaFree(d->X);
    cudaFree(d->T);
}

void evaluate(MLP* m, Data* d, int loss, float* l, float* acc) {
    reset_metrics(m);
    for (int s = 0; s < d->n; s += m->cap) {
        int n = d->n - s;
        if (n > m->cap) n = m->cap;
        forward(m, d->X + s * IMG, n);
        add_metrics(m, d->T + s * CLASSES, n, loss);
    }
    read_metrics(m, d->n, loss, l, acc);
}

void train(MLP* m, Data* tr, Data* va, int epochs, int batch, float lr, float wd, int loss) {
    int num_batches = (tr->n + batch - 1) / batch;

    for (int ep = 0; ep < epochs; ep++) {
        for (int bi = 0; bi < num_batches; bi++) {
            int start = bi * batch;
            int n = tr->n - start;
            if (n > batch) n = batch;

            float* X = tr->X + start * IMG;
            float* T = tr->T + start * CLASSES;

            forward(m, X, n);

            int show = ((bi + 1) % 100 == 0) || (bi == num_batches - 1);
            float train_loss = 0, train_acc = 0;
            if (show) {
                reset_metrics(m);
                add_metrics(m, T, n, loss);
                read_metrics(m, n, loss, &train_loss, &train_acc);
            }

            backward(m, X, T, n, loss);
            update(m, lr, wd);

            if (show) {
                float val_loss, val_acc;
                evaluate(m, va, loss, &val_loss, &val_acc);
                printf("\rEpoch %d/%d - Batch %d/%d - train-loss: %.6f train-acc: %.6f val-loss: %.6f val-acc: %.6f ",
                       ep + 1, epochs, bi + 1, num_batches, train_loss, train_acc, val_loss, val_acc);
                fflush(stdout);
            }
        }
        printf("\n");
    }
}