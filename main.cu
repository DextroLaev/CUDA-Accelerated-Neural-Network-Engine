#include "train.cu"

int main(int argc, char** argv) {
    const char* data_dir = ".";
    int epochs = 10;
    int batch = 64;
    int layers = 3;
    int hidden = 128;
    float lr = 0.001f;
    float wd = 0.0f;
    int act = RELU;
    int loss = CROSS_ENTROPY;

    for (int i = 1; i + 1 < argc; i += 2) {
        const char* a = argv[i];
        const char* v = argv[i + 1];
        if (strcmp(a, "-d") == 0) data_dir = v;
        else if (strcmp(a, "-e") == 0) epochs = atoi(v);
        else if (strcmp(a, "-b") == 0) batch = atoi(v);
        else if (strcmp(a, "-lr") == 0) lr = atof(v);
        else if (strcmp(a, "-w_d") == 0) wd = atof(v);
        else if (strcmp(a, "-nhl") == 0) layers = atoi(v);
        else if (strcmp(a, "-sz") == 0) hidden = atoi(v);
        else if (strcmp(a, "-a") == 0) act = parse_act(v);
        else if (strcmp(a, "-l") == 0) loss = parse_loss(v);
        else {
            printf("unknown option %s\n", a);
            return 1;
        }
    }

    if (layers + 1 > MAX_LAYERS) {
        printf("too many layers, max is %d\n", MAX_LAYERS - 1);
        return 1;
    }

    Data train_set, val_set, test_set;
    load_mnist(data_dir, &train_set, &val_set, &test_set);
    printf("train %d  val %d  test %d\n", train_set.n, val_set.n, test_set.n);

    int sizes[MAX_LAYERS + 1];
    sizes[0] = IMG;
    for (int i = 1; i <= layers; i++) sizes[i] = hidden;
    sizes[layers + 1] = CLASSES;

    int cap = batch > 1024 ? batch : 1024;

    MLP m;
    mlp_init(&m, sizes, layers + 1, act, cap);

    train(&m, &train_set, &val_set, epochs, batch, lr, wd, loss);

    float test_loss, test_acc;
    evaluate(&m, &test_set, loss, &test_loss, &test_acc);
    printf("Test loss:- %f\n", test_loss);
    printf("Test Acc:- %f\n", test_acc);

    mlp_free(&m);
    free_data(&train_set);
    free_data(&val_set);
    free_data(&test_set);
    return 0;
}