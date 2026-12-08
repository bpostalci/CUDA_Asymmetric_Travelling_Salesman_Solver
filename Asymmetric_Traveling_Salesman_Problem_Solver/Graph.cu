#include "Graph.cuh"
#include "CudaHelper.cuh"
#include "VectorHelper.cuh"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <stdexcept>

namespace atspSolver
{
	Graph::Graph(int numberOfNodes)
		: numberOfNodes_(numberOfNodes),
		  adjacencyMatrix_(numberOfNodes > 0 ? static_cast<std::size_t>(numberOfNodes) * numberOfNodes : 0)
	{
		if (numberOfNodes <= 0)
		{
			throw std::invalid_argument("Number of nodes must be positive.");
		}
		generateGraph();
	}

	Graph::Graph(const double* adjacencyMatrix, int numberOfNodes)
		: numberOfNodes_(numberOfNodes)
	{
		if (numberOfNodes <= 0)
		{
			throw std::invalid_argument("Number of nodes must be positive.");
		}
		if (adjacencyMatrix == nullptr)
		{
			throw std::invalid_argument("Adjacency matrix pointer must not be null.");
		}
		const std::size_t totalElements = static_cast<std::size_t>(numberOfNodes) * numberOfNodes;
		adjacencyMatrix_.assign(adjacencyMatrix, adjacencyMatrix + totalElements);
	}

	double Graph::operator()(int row, int col) const
	{
		if (row < 0 || row >= numberOfNodes_ || col < 0 || col >= numberOfNodes_)
		{
			throw std::out_of_range("Graph row or column index out of range.");
		}
		return adjacencyMatrix_[static_cast<std::size_t>(col) + static_cast<std::size_t>(row) * numberOfNodes_];
	}

	double Graph::operator[](int index) const
	{
		if (index < 0 || static_cast<std::size_t>(index) >= adjacencyMatrix_.size())
		{
			throw std::out_of_range("Graph linear index out of range.");
		}
		return adjacencyMatrix_[static_cast<std::size_t>(index)];
	}

	Graph Graph::operator+(const Graph& graph) const
	{
		if (numberOfNodes_ != graph.numberOfNodes_)
		{
			throw std::invalid_argument("Cannot add graphs with different node counts.");
		}

		const int totalElements = numberOfNodes_ * numberOfNodes_;
		const std::size_t totalBytes = sizeof(double) * static_cast<std::size_t>(totalElements);

		double* devAdjacencyMatrix1 = nullptr;
		double* devAdjacencyMatrix2 = nullptr;
		double* devAdjacencyMatrixDst = nullptr;

		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devAdjacencyMatrix1), totalBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devAdjacencyMatrix2), totalBytes));
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devAdjacencyMatrixDst), totalBytes));
		CUDA_ERR_CHECK(cudaMemcpy(devAdjacencyMatrix1, graph.adjacencyMatrix_.data(), totalBytes, cudaMemcpyHostToDevice));
		CUDA_ERR_CHECK(cudaMemcpy(devAdjacencyMatrix2, adjacencyMatrix_.data(), totalBytes, cudaMemcpyHostToDevice));

		cudaEvent_t start = nullptr;
		cudaEvent_t stop = nullptr;
		CUDA_ERR_CHECK(cudaEventCreate(&start));
		CUDA_ERR_CHECK(cudaEventCreate(&stop));
		CUDA_ERR_CHECK(cudaEventRecord(start, 0));

		const int blocks = computeBlocksPerGrid(totalElements);
		d_sumVectorElements<<<blocks, threadsPerBlock>>>(devAdjacencyMatrix1, devAdjacencyMatrix2, devAdjacencyMatrixDst, totalElements);
		CUDA_ERR_CHECK(cudaGetLastError());

		CUDA_ERR_CHECK(cudaEventRecord(stop, 0));
		CUDA_ERR_CHECK(cudaEventSynchronize(stop));
		float elapsedTime = 0.0f;
		CUDA_ERR_CHECK(cudaEventElapsedTime(&elapsedTime, start, stop));
		CUDA_ERR_CHECK(cudaEventDestroy(start));
		CUDA_ERR_CHECK(cudaEventDestroy(stop));

		std::cout << "\n---> Duration in Graph addition: " << elapsedTime << " ms. <---\n\n";

		std::vector<double> result(static_cast<std::size_t>(totalElements));
		CUDA_ERR_CHECK(cudaMemcpy(result.data(), devAdjacencyMatrixDst, totalBytes, cudaMemcpyDeviceToHost));

		CUDA_ERR_CHECK(cudaFree(devAdjacencyMatrix1));
		CUDA_ERR_CHECK(cudaFree(devAdjacencyMatrix2));
		CUDA_ERR_CHECK(cudaFree(devAdjacencyMatrixDst));

		return Graph(result.data(), numberOfNodes_);
	}

	void Graph::generateGraph()
	{
		static std::atomic<unsigned long long> seedCounter{0};

		const int totalElements = numberOfNodes_ * numberOfNodes_;
		const std::size_t totalBytes = sizeof(double) * static_cast<std::size_t>(totalElements);

		double* devAdjacencyMatrix = nullptr;
		CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(&devAdjacencyMatrix), totalBytes));

		cudaEvent_t start = nullptr;
		cudaEvent_t stop = nullptr;
		CUDA_ERR_CHECK(cudaEventCreate(&start));
		CUDA_ERR_CHECK(cudaEventCreate(&stop));
		CUDA_ERR_CHECK(cudaEventRecord(start, 0));

		const unsigned long long seed =
			static_cast<unsigned long long>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) ^
			(++seedCounter * 0x9e3779b97f4a7c15ULL);
		const int blocks = computeBlocksPerGrid(totalElements);
		d_fillVectorRandomly<<<blocks, threadsPerBlock>>>(devAdjacencyMatrix, numberOfNodes_, seed);
		CUDA_ERR_CHECK(cudaGetLastError());

		CUDA_ERR_CHECK(cudaEventRecord(stop, 0));
		CUDA_ERR_CHECK(cudaEventSynchronize(stop));
		float elapsedTime = 0.0f;
		CUDA_ERR_CHECK(cudaEventElapsedTime(&elapsedTime, start, stop));
		CUDA_ERR_CHECK(cudaEventDestroy(start));
		CUDA_ERR_CHECK(cudaEventDestroy(stop));

		std::cout << "\n---> Duration in Graph generation with random numbers: " << elapsedTime << " ms. <---\n";

		CUDA_ERR_CHECK(cudaMemcpy(adjacencyMatrix_.data(), devAdjacencyMatrix, totalBytes, cudaMemcpyDeviceToHost));
		CUDA_ERR_CHECK(cudaFree(devAdjacencyMatrix));
	}

	int Graph::getNumberOfNodes() const
	{
		return numberOfNodes_;
	}

	const double* Graph::data() const
	{
		return adjacencyMatrix_.data();
	}

	void Graph::display() const
	{
		displayMatrix(adjacencyMatrix_.data(), numberOfNodes_, numberOfNodes_);
	}
}
