#include "VectorHelper.cuh"
#include <curand_kernel.h>
#include <iostream>
#include <sstream>

namespace atspSolver
{
	// Device kernels
	__global__ void d_fillVectorRandomly(double* matrix, int numberOfNodes, unsigned long long seed)
	{
		const int size = numberOfNodes * numberOfNodes;
		int tid = threadIdx.x + blockIdx.x * blockDim.x;
		if (tid >= size)
		{
			return;
		}

		curandState_t state;
		curand_init(seed, static_cast<unsigned long long>(tid), 0, &state);

		while (tid < size)
		{
			const int row = tid / numberOfNodes;
			const int col = tid % numberOfNodes;
			matrix[tid] = (row == col) ? 0.0 : static_cast<double>(curand(&state) % 1000 + 50);
			tid += blockDim.x * gridDim.x;
		}
	}

	__global__ void d_copyVectorElements(double* dst, const double* src, int size)
	{
		int tid = threadIdx.x + blockIdx.x * blockDim.x;

		while (tid < size)
		{
			dst[tid] = src[tid];
			tid += blockDim.x * gridDim.x;
		}
	}

	__global__ void d_sumVectorElements(const double* v1, const double* v2, double* dst, int size)
	{
		int tid = threadIdx.x + blockIdx.x * blockDim.x;

		while (tid < size)
		{
			dst[tid] = v1[tid] + v2[tid];
			tid += blockDim.x * gridDim.x;
		}
	}

	// Host helpers
	void displayMatrix(const double* matrix, int numberOfRows, int numberOfCols)
	{
		if (matrix == nullptr || numberOfRows <= 0 || numberOfCols <= 0)
		{
			return;
		}

		std::ostringstream stream;
		const int totalElements = numberOfRows * numberOfCols;
		for (int i = 0; i < numberOfRows; ++i)
		{
			for (int j = 0; j < numberOfCols; ++j)
			{
				const int index = j + i * numberOfCols;
				stream << "m[" << index << "]: " << matrix[index];
				if (index + 1 < totalElements)
				{
					stream << ", ";
				}
			}
			stream << '\n';
		}
		std::cout << stream.str();
	}
}
