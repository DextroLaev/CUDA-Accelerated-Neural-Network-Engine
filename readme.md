# Autograd Engine for MLP in CUDA

A small neural network engine for multi-layer perceptrons, written in C and CUDA. It trains a fully connected network on MNIST entirely on the GPU, with the forward pass, backpropagation and SGD updates implemented as hand-written CUDA kernels. No cuBLAS, cuDNN or deep learning framework is used.

It is a CUDA port of a NumPy MLP engine, written to be easy to read and learn from.

## Features

- Fully connected network with any number of hidden layers (up to 15) and any width
- Activations: identity, sigmoid, tanh, ReLU
- Softmax output layer
- Losses: cross-entropy and mean squared error
- Mini-batch SGD with optional L2 weight decay
- Xavier (uniform) weight initialisation
- Shared memory used in the matmul, transpose and reduction kernels
- Trained model saved to disk and evaluated by a separate program

## Project structure

| File | What it contains |
|------|------------------|
| `linalg.cu` | GPU helpers (allocation, copies, fill) and the core math kernels: tiled matmul, tiled transpose, column sum, SGD update |
| `activations.cu` | Activation functions and their derivatives, the bias + activation kernel, softmax, the activation backward kernel |
| `model.cu` | The `MLP` struct that holds the whole network, weight initialisation, allocation and the forward pass |
| `backprop.cu` | Output error for each loss, loss and accuracy computation, the backward pass, the SGD update |
| `train.cu` | MNIST loading, evaluation and the training loop |
| `main.cu` | Command-line options, builds the network, trains it, saves it to `model.bin` |

There are no header files. Each file includes the one before it:

```
linalg.cu -> activations.cu -> model.cu -> backprop.cu -> train.cu -> main.cu
```

`main.cu` is compiled as separate programs.

## How it works

### Where the network is stored

The whole network lives in one struct, `MLP`, in `model.cu`. The struct itself is in CPU memory, but every array it points to is in GPU global memory:

| Field | Shape | Meaning |
|-------|-------|---------|
| `W[l]` | in x out | weights of layer l |
| `b[l]` | out | biases of layer l |
| `dW[l]`, `db[l]` | same as `W[l]`, `b[l]` | gradients for the current batch |
| `Z[l]` | batch x out | pre-activation values (needed for the backward pass) |
| `H[l]` | batch x out | post-activation values (input to the next layer) |
| `D[l]` | batch x out | deltas, dLoss/dZ, during backprop |
| `P` | batch x 10 | softmax output probabilities |
| `tmp` | scratch | used for transposes in the backward pass |

All matrices are flat arrays in row-major order: element (i, j) is at `i * cols + j`.

### Forward pass

For each hidden layer:

```
Z = input * W + b
H = activation(Z)
```

The last layer applies softmax instead of an activation. The matrix product uses the tiled matmul kernel; the bias add and the activation are fused into one kernel.

### Backward pass

The error at the output is computed first:

- Cross-entropy with softmax: `D = P - T`
- MSE with softmax: `D_j = p_j * ((p_j - t_j) - sum_k (p_k - t_k) * p_k)`

Then, going from the last layer to the first:

```
dW[l]   = input^T * D[l]
db[l]   = column sums of D[l]
D[l-1]  = (D[l] * W[l]^T) * activation'(Z[l-1])
```

Gradients are summed over the batch, so the learning rate should be adjusted if the batch size changes.

### Update

```
W = W - lr * (dW + weight_decay * W)
b = b - lr * db
```

Weight decay is not applied to biases.

## Important components

### Tiled matrix multiply (`matmul_kernel`)

Each 16 x 16 thread block computes a 16 x 16 tile of the output. It walks along the shared dimension, loading one tile of A and one tile of B into shared memory per step. Every value loaded from global memory is reused 16 times from shared memory, which cuts global memory traffic by about 16x. Two `__syncthreads()` calls per step make sure a tile is fully loaded before it is used, and fully used before it is overwritten.

### Tiled transpose (`transpose_kernel`)

A 16 x 16 block reads a tile row by row into shared memory and writes it back out with rows and columns swapped. Both the global reads and writes are coalesced. The tile is padded to 16 x 17 to avoid shared memory bank conflicts.

### Column sum (`colsum_kernel`)

Used for bias gradients. Each column gets one block of 256 threads; the threads split the rows between them and combine their partial sums with a tree reduction in shared memory.

### Loss and accuracy (`loss_acc_kernel`)

Each thread handles one sample. The block adds up its losses and correct counts in shared memory and then does a single `atomicAdd` per block into the global totals, instead of one per sample.

### Softmax (`softmax_kernel`)

One thread per row. The row maximum is subtracted before `exp` so large values cannot overflow.

## Requirements

- An NVIDIA GPU
- CUDA Toolkit (for `nvcc`)
- The MNIST dataset in its original IDX format

## Getting the data

Download the four MNIST files and unzip them into one folder:

```
train-images.idx3-ubyte
train-labels.idx1-ubyte
t10k-images.idx3-ubyte
t10k-labels.idx1-ubyte
```

By default the programs look for these files in the current directory. Use `-d` to point to another folder.

The first 54,000 training images are used for training and the last 6,000 for validation. The 10,000 test images are used by final test score in `main.cu`.

## Building

```
nvcc -o mlp main.cu
```

## Training

```
./mlp
```

or with options:

```
./mlp -d ./mnist -e 10 -b 64 -lr 0.001 -nhl 3 -sz 128 -a ReLU -l cross_entropy
```

| Option | Meaning | Default |
|--------|---------|---------|
| `-d` | folder containing the MNIST files | `.` |
| `-e` | number of epochs | 10 |
| `-b` | batch size | 64 |
| `-lr` | learning rate | 0.001 |
| `-w_d` | weight decay (L2) | 0 |
| `-nhl` | number of hidden layers | 3 |
| `-sz` | neurons per hidden layer | 128 |
| `-a` | activation: `identity`, `sigmoid`, `tanh`, `ReLU` | `ReLU` |
| `-l` | loss: `cross_entropy`, `mean_squared_error` | `cross_entropy` |

During training, a status line is printed every 100 batches:

```
Epoch 1/10 - Batch 800/844 - train-loss: ... train-acc: ... val-loss: ... val-acc: ...
```

At the end the test loss and accuracy are printed and the trained network is saved to `model.bin`.

## Possible extensions

- Momentum, RMSProp, Adam and Nadam optimisers (extra buffers per parameter and one element-wise kernel each)
- Shuffling the training data every epoch
- Using CUDA streams to compute weight and bias gradients in parallel with the backward pass
- Replacing the hand-written matmul with cuBLAS for comparison