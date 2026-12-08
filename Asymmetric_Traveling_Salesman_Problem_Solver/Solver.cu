#include "Solver.cuh"
#include "CudaHelper.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace atspSolver
{
	namespace
	{
		constexpr int MaxGpuHeldKarpNodes = 23;

		void searchPermutations(std::vector<int>& nodes, int l, int r, const Graph& graph, fullCycle& bestCycle, bool& hasBest)
		{
			if (l == r)
			{
				nodes.push_back(nodes[0]);
				const double cost = calculateCost(nodes, graph);
				if (!hasBest || cost < bestCycle.totalCost)
				{
					bestCycle.path = nodes;
					bestCycle.totalCost = cost;
					hasBest = true;
				}
				nodes.pop_back();
				return;
			}

			for (int i = l; i <= r; ++i)
			{
				std::swap(nodes[l], nodes[i]);
				searchPermutations(nodes, l + 1, r, graph, bestCycle, hasBest);
				std::swap(nodes[l], nodes[i]);
			}
		}

		__global__ void d_heldKarpInit(const double* __restrict__ adj,
			int m,
			double* __restrict__ dp,
			std::uint8_t* __restrict__ parent)
		{
			const int last = threadIdx.x + blockIdx.x * blockDim.x;
			if (last >= m)
			{
				return;
			}
			const std::size_t mask = static_cast<std::size_t>(1u) << last;
			const std::size_t idx = mask * static_cast<std::size_t>(m) + static_cast<std::size_t>(last);
			dp[idx] = adj[last + 1];
			parent[idx] = 0xFFu;
		}

		__global__ void d_heldKarpLayer(const double* __restrict__ adj,
			const std::uint32_t* __restrict__ layerMasks,
			std::size_t numLayerMasks,
			int k,
			int n,
			int m,
			double* __restrict__ dp,
			std::uint8_t* __restrict__ parent)
		{
			const std::size_t totalWork = numLayerMasks * static_cast<std::size_t>(k);
			std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

			for (; tid < totalWork; tid += stride)
			{
				const std::size_t maskIdx = tid / static_cast<std::size_t>(k);
				const int nthBit = static_cast<int>(tid % static_cast<std::size_t>(k));
				const std::uint32_t mask = layerMasks[maskIdx];

				std::uint32_t tmp = mask;
				for (int b = 0; b < nthBit; ++b)
				{
					tmp &= (tmp - 1u);
				}
				const int last = __ffs(static_cast<int>(tmp)) - 1;
				const std::uint32_t prevMask = mask ^ (1u << last);

				double bestCost = 0.0;
				std::uint8_t bestPrev = 0;
				bool hasBest = false;

				std::uint32_t rem = prevMask;
				while (rem != 0u)
				{
					const int prev = __ffs(static_cast<int>(rem)) - 1;
					rem &= (rem - 1u);

					const double cand = dp[static_cast<std::size_t>(prevMask) * m + prev] +
						adj[(prev + 1) * n + (last + 1)];
					if (!hasBest || cand < bestCost)
					{
						bestCost = cand;
						bestPrev = static_cast<std::uint8_t>(prev);
						hasBest = true;
					}
				}

				const std::size_t outIdx = static_cast<std::size_t>(mask) * m + last;
				dp[outIdx] = bestCost;
				parent[outIdx] = bestPrev;
			}
		}

		__global__ void d_heldKarpFinish(const double* __restrict__ adj,
			const double* __restrict__ dp,
			const std::uint8_t* __restrict__ parent,
			int n,
			int m,
			int* __restrict__ outPath,
			double* __restrict__ outCost)
		{
			if (blockIdx.x != 0 || threadIdx.x != 0)
			{
				return;
			}

			const std::uint32_t fullMask = (1u << m) - 1u;
			double bestCost = 0.0;
			int bestLast = 0;
			bool hasBest = false;

			for (int last = 0; last < m; ++last)
			{
				const double cand = dp[static_cast<std::size_t>(fullMask) * m + last] +
					adj[(last + 1) * n];
				if (!hasBest || cand < bestCost)
				{
					bestCost = cand;
					bestLast = last;
					hasBest = true;
				}
			}

			*outCost = bestCost;
			outPath[0] = 0;
			outPath[n] = 0;

			std::uint32_t mask = fullMask;
			int curr = bestLast;
			for (int pos = n - 1; pos >= 1; --pos)
			{
				outPath[pos] = curr + 1;
				const std::uint8_t prev = parent[static_cast<std::size_t>(mask) * m + curr];
				mask ^= (1u << curr);
				curr = static_cast<int>(prev);
			}
		}

		int popcount32(std::uint32_t x)
		{
			int count = 0;
			while (x != 0u)
			{
				x &= (x - 1u);
				++count;
			}
			return count;
		}
	}

	void fullCycle::display() const
	{
		std::ostringstream stream;
		const std::size_t pathSize = path.size();

		for (std::size_t i = 0; i < pathSize; ++i)
		{
			stream << path[i];
			if (i + 1 < pathSize)
			{
				stream << " -> ";
			}
		}
		stream << "  |  cost: " << totalCost;
		std::cout << stream.str() << std::endl;
	}

	double calculateCost(const std::vector<int>& v, const Graph& graph)
	{
		double result = 0.0;
		for (std::size_t i = 0; i + 1 < v.size(); ++i)
		{
			result += graph(v[i], v[i + 1]);
		}
		return result;
	}

	fullCycle findOptimalPath(const Graph& graph)
	{
		const int n = graph.getNumberOfNodes();
		if (n <= 0)
		{
			return fullCycle();
		}
		if (n == 1)
		{
			return fullCycle({0, 0}, graph(0, 0));
		}
		if (n > MaxGpuHeldKarpNodes)
		{
			throw std::invalid_argument("Exact GPU Held-Karp solver supports at most 23 nodes.");
		}

		const int m = n - 1;
		const std::uint32_t numMasks = 1u << m;
		const std::size_t dpEntries = static_cast<std::size_t>(numMasks) * static_cast<std::size_t>(m);

		// Group all non-empty masks by popcount so every GPU thread in a layer does valid work.
		std::vector<std::size_t> layerCounts(static_cast<std::size_t>(m) + 1, 0);
		for (std::uint32_t mask = 1u; mask < numMasks; ++mask)
		{
			++layerCounts[static_cast<std::size_t>(popcount32(mask))];
		}

		std::vector<std::size_t> layerOffsets(static_cast<std::size_t>(m) + 2, 0);
		for (int k = 1; k <= m; ++k)
		{
			layerOffsets[static_cast<std::size_t>(k) + 1] = layerOffsets[static_cast<std::size_t>(k)] + layerCounts[static_cast<std::size_t>(k)];
		}

		std::vector<std::uint32_t> masksByLayer(static_cast<std::size_t>(numMasks) - 1);
		std::vector<std::size_t> writeCursor = layerOffsets;
		for (std::uint32_t mask = 1u; mask < numMasks; ++mask)
		{
			const std::size_t k = static_cast<std::size_t>(popcount32(mask));
			masksByLayer[writeCursor[k]++] = mask;
		}

		double* devAdj = nullptr;
		double* devDp = nullptr;
		std::uint8_t* devParent = nullptr;
		std::uint32_t* devLayerMasks = nullptr;
		int* devOutPath = nullptr;
		double* devOutCost = nullptr;

		const std::size_t adjBytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(n) * sizeof(double);
		const std::size_t dpBytes = dpEntries * sizeof(double);
		const std::size_t parentBytes = dpEntries * sizeof(std::uint8_t);
		const std::size_t maskBytes = masksByLayer.size() * sizeof(std::uint32_t);
		const std::size_t pathBytes = static_cast<std::size_t>(n + 1) * sizeof(int);

		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devAdj), adjBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devDp), dpBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devParent), parentBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devLayerMasks), maskBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devOutPath), pathBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devOutCost), sizeof(double)));

		CUDA_ERR_CHECK(cudaMemcpy(devAdj, graph.data(), adjBytes, cudaMemcpyHostToDevice));
		CUDA_ERR_CHECK(cudaMemcpy(devLayerMasks, masksByLayer.data(), maskBytes, cudaMemcpyHostToDevice));

		cudaEvent_t start = nullptr;
		cudaEvent_t stop = nullptr;
		CUDA_ERR_CHECK(cudaEventCreate(&start));
		CUDA_ERR_CHECK(cudaEventCreate(&stop));
		CUDA_ERR_CHECK(cudaEventRecord(start, 0));

		d_heldKarpInit<<<computeBlocksPerGrid(m), threadsPerBlock>>>(devAdj, m, devDp, devParent);
		CUDA_ERR_CHECK(cudaGetLastError());

		constexpr int maxGridBlocks = 65535;
		for (int k = 2; k <= m; ++k)
		{
			const std::size_t offset = layerOffsets[static_cast<std::size_t>(k)];
			const std::size_t count = layerCounts[static_cast<std::size_t>(k)];
			const std::size_t totalWork = count * static_cast<std::size_t>(k);
			const int blocks = static_cast<int>(std::min<std::size_t>(
				(totalWork + threadsPerBlock - 1) / threadsPerBlock,
				static_cast<std::size_t>(maxGridBlocks)));

			d_heldKarpLayer<<<blocks, threadsPerBlock>>>(
				devAdj, devLayerMasks + offset, count, k, n, m, devDp, devParent);
			CUDA_ERR_CHECK(cudaGetLastError());
		}

		d_heldKarpFinish<<<1, 1>>>(devAdj, devDp, devParent, n, m, devOutPath, devOutCost);
		CUDA_ERR_CHECK(cudaGetLastError());

		CUDA_ERR_CHECK(cudaEventRecord(stop, 0));
		CUDA_ERR_CHECK(cudaEventSynchronize(stop));
		float elapsedTime = 0.0f;
		CUDA_ERR_CHECK(cudaEventElapsedTime(&elapsedTime, start, stop));
		CUDA_ERR_CHECK(cudaEventDestroy(start));
		CUDA_ERR_CHECK(cudaEventDestroy(stop));

		std::cout << "\n---> Duration in GPU Held-Karp ATSP solver: " << elapsedTime << " ms. <---\n";

		std::vector<int> bestPath(static_cast<std::size_t>(n + 1));
		double bestCost = 0.0;
		CUDA_ERR_CHECK(cudaMemcpy(bestPath.data(), devOutPath, pathBytes, cudaMemcpyDeviceToHost));
		CUDA_ERR_CHECK(cudaMemcpy(&bestCost, devOutCost, sizeof(double), cudaMemcpyDeviceToHost));

		CUDA_ERR_CHECK(cudaFree(devAdj));
		CUDA_ERR_CHECK(cudaFree(devDp));
		CUDA_ERR_CHECK(cudaFree(devParent));
		CUDA_ERR_CHECK(cudaFree(devLayerMasks));
		CUDA_ERR_CHECK(cudaFree(devOutPath));
		CUDA_ERR_CHECK(cudaFree(devOutCost));

		return fullCycle(std::move(bestPath), bestCost);
	}

	fullCycle findOptimalPathCpu(const Graph& graph)
	{
		const int numberOfNodes = graph.getNumberOfNodes();
		if (numberOfNodes <= 0)
		{
			return fullCycle();
		}
		if (numberOfNodes == 1)
		{
			return fullCycle({0, 0}, graph(0, 0));
		}

		std::vector<int> nodes;
		nodes.reserve(static_cast<std::size_t>(numberOfNodes) + 1);
		for (int i = 0; i < numberOfNodes; ++i)
		{
			nodes.push_back(i);
		}

		fullCycle bestCycle;
		bestCycle.totalCost = std::numeric_limits<double>::infinity();
		bool hasBest = false;

		// Fixing node 0 as the start eliminates redundant cyclic rotations: (n - 1)! tours instead of n!.
		searchPermutations(nodes, 1, numberOfNodes - 1, graph, bestCycle, hasBest);
		return bestCycle;
	}
}
