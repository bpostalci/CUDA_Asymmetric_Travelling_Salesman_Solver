#pragma once

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

namespace atspSolver
{
	__global__ void d_fillVectorRandomly(double* matrix, int numberOfNodes, unsigned long long seed);
	void displayMatrix(const double* matrix, int numberOfRows, int numberOfCols);
}
