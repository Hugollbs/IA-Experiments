# AI experiments

Small experiments to learn how machine learning works in practice, with PyTorch.

## Two spirals

A two-hidden-layer network learns to separate two interleaved spirals. Test accuracy: **99.9%** on newly drawn points.

![Loss and decision boundary](results/spirals.png)

## CPU vs GPU matrix multiplication (Apple M1)

Average time of one `n x n` product, one run of the benchmark.

| n | cpu (ms) | mps (ms) |
|---|---|---|
| 64 | 0.002 | 0.818 |
| 256 | 0.030 | 0.897 |
| 1024 | 3.658 | 1.914 |
| 4096 | 255.777 | 90.469 |

For small matrices the CPU wins: launching work on the GPU costs more than the computation. The GPU is ahead for large ones.

## Run

```bash
uv run python experiments/spirals.py
uv run python experiments/matmul_benchmark.py
```

`00_env.ipynb` is the first notebook, used to check the setup.
