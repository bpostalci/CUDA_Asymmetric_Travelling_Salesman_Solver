# CUDA Asymmetric Travelling Salesman Solver

A C++/CUDA project that generates random weighted directed graphs (adjacency matrices) and performs matrix addition on the GPU with CUDA, then finds the exact minimum-cost Hamiltonian cycle for the Asymmetric Travelling Salesman Problem (ATSP).

## Overview

- **GPU (CUDA):**
  - Random directed adjacency matrix generation using device-side cuRAND (`d_fillVectorRandomly`)
  - Element-wise graph/matrix addition (`d_sumVectorElements`)
  - CUDA event timing and error checking (`CudaHelper`)
- **CPU (C++):**
  - Exact ATSP tour search (`findOptimalPath`) evaluating all $(n - 1)!$ unique Hamiltonian cycles in $O(n)$ memory

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (`nvcc`)
- CMake 3.18+ and a C++17 compiler

## Build & Run (CMake)

```bash
cmake -S . -B build
cmake --build build --config Release
./build/atsp_solver
```

To target a specific GPU compute capability (e.g. `sm_86`):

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
├── Solver.cuh / .cu          # Exact ATSP optimal tour solver
└── kernel.cu                 # Demo entry point
```
