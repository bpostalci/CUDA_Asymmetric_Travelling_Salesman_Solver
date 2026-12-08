# CUDA Asymmetric Travelling Salesman Solver

A C++/CUDA project that generates random weighted directed graphs (adjacency matrices), performs matrix addition, and finds the exact minimum-cost Hamiltonian cycle for the Asymmetric Travelling Salesman Problem (ATSP) on the GPU using CUDA.

## Overview

- **Random graph generation (CUDA):** Device-side cuRAND kernel (`d_fillVectorRandomly`) with per-call seeding and zeroed diagonal self-loops.
- **Matrix addition (CUDA):** Element-wise GPU addition (`d_sumVectorElements`) with CUDA event timing.
- **Exact ATSP solver (CUDA):** Parallel **Held-Karp dynamic programming** (`findOptimalPath`, $O(n^2 \cdot 2^{n-1})$ time, up to 23 nodes) grouped by subset popcount so every thread in a layer computes an independent `(mask, last)` state in parallel, with GPU-side optimal path reconstruction. A CPU backtracking reference solver (`findOptimalPathCpu`) is also included.

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (`nvcc`)
- CMake 3.18+ and a C++17 compiler

## Build & Run (CMake)

```bash
cmake -S . -B build
cmake --build build --config Release
./build/atsp_solver        # defaults to 20 nodes
./build/atsp_solver 15     # pass any node count from 1 to 23
```

To target a specific GPU compute capability (e.g. `sm_86` for RTX 3070 Ti):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

> **Visual Studio:** A legacy Visual Studio 2017 / CUDA 10.1 solution (`Asymmetric_Traveling_Salesman_Problem_Solver.sln`) is also included, though CMake is recommended for modern toolchains.

## Project Structure

```text
Asymmetric_Traveling_Salesman_Problem_Solver/
├── CudaHelper.cuh / .cu      # CUDA error checking and grid launch helpers
├── VectorHelper.cuh / .cu    # CUDA kernels (random fill, copy, sum) and matrix printer
├── Graph.cuh / .cu           # Adjacency-matrix Graph class with CUDA generation and addition
├── Solver.cuh / .cu          # Exact CUDA Held-Karp GPU solver + CPU reference solver
└── kernel.cu                 # Demo entry point (optional CLI node count)
```
