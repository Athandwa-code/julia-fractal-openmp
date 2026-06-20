# Parallel Julia Set Fractal Generation

Generates Julia set fractal images using five different OpenMP parallelization strategies, benchmarked against a serial baseline to compare speedup and scalability across thread counts.

Built for COMS3008A (Parallel Computing), University of the Witwatersrand.

## What it does

A Julia set is a fractal in the complex plane defined by iterating `z(n+1) = z(n)² + c` for a fixed complex constant `c`. Each pixel in an `M × M` image grid is computed independently: a point is colored if the iteration stays bounded after 300 iterations, and left black otherwise. Because every pixel's computation is independent of every other, this problem is **embarrassingly parallel** — making it a useful testbed for comparing parallelization strategies.

This implementation computes a 768×768 Julia set image six ways:

1. **Serial baseline** — single-threaded reference implementation
2. **1D row-wise (cyclic)** — threads claim rows in round-robin order (`thread t` handles rows `t, t+T, t+2T, ...`)
3. **1D column-wise (cyclic)** — same idea, but by column
4. **2D row-block** — each thread gets a contiguous block of `M/T` rows
5. **2D column-block** — each thread gets a contiguous block of `M/T` columns
6. **OpenMP `parallel for collapse(2)`** — lets the OpenMP runtime handle decomposition automatically

Each version writes its output as a `.ppm` image to `output/`, and all six produce pixel-identical images — only the decomposition strategy and runtime differ.

## Results

Benchmarked across 1, 2, 4, 6, 8, 10, 12, 14, and 16 threads, with speedup measured as `T_serial / T_parallel`.

| Strategy | Peak speedup (16 threads) |
|---|---|
| **1D column-wise** | **~5.35x** (best) |
| 1D row-wise | ~5.19x |
| 2D column-block | ~5.02x |
| 2D row-block | ~3.22x |
| OpenMP `for` (auto) | ~3.20x |

**Key finding:** the cyclic decompositions (row-wise and column-wise) significantly outperformed the block decompositions. This is because the Julia set has highly uneven per-pixel cost — some points escape the iteration in just a few steps, others take the full 300 iterations. Cyclic distribution spreads expensive and cheap pixels evenly across all threads, while block decomposition can leave some threads with disproportionately expensive regions while others sit idle. In this workload, **load balancing mattered more than cache locality.**

Full methodology, performance plots, and discussion are in [`report.pdf`](./report.pdf).

## Build & run

Requires a C++ compiler with OpenMP support (e.g. `g++`).

```bash
g++ -fopenmp -O2 fractal.cpp -o fractal
mkdir -p output
./fractal
```

This runs all six implementations sequentially, prints timing and speedup for each to stdout, and saves output images to `output/` as `.ppm` files. PPM files can be viewed directly with most image viewers or converted with tools like ImageMagick:

```bash
convert output/fractal_serial.ppm output/fractal_serial.png
```

## Tech

C++, OpenMP

## Author

Athandwa Mathole — Final-year Computer Science, University of the Witwatersrand
