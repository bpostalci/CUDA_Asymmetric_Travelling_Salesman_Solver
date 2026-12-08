#pragma once

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#define CUDA_ERR_CHECK(code) ::atspSolver::checkCudaErrors((code), __FILE__, __LINE__)

namespace atspSolver
{
	constexpr int threadsPerBlock = 256;

	inline int computeBlocksPerGrid(int numElements)
	{
		return (numElements + threadsPerBlock - 1) / threadsPerBlock;
	}

	void checkCudaErrors(cudaError_t err, const char* file, int line);
}
