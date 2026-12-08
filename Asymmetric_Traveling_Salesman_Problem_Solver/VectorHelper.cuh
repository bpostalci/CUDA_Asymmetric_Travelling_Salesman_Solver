#pragma once

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

namespace atspSolver
{
	__global__ void d_fillVectorRandomly(double* matrix, int numberOfNodes, unsigned long long seed);
	__global__ void d_copyVectorElements(double* dst, const double* src, int size);
	__global__ void d_sumVectorElements(const double* v1, const double* v2, double* dst, int size);
	void displayMatrix(const double* matrix, int numberOfRows, int numberOfCols);
}
