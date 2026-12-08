#include "CudaHelper.cuh"
#include <cstdlib>
#include <iostream>

namespace atspSolver
{
	void checkCudaErrors(cudaError_t err, const char* file, int line)
	{
		if (err != cudaSuccess)
		{
			std::cerr << "CUDA error at " << file << ":" << line << " - "
				<< cudaGetErrorString(err) << std::endl;
			std::exit(static_cast<int>(err));
		}
	}
}
