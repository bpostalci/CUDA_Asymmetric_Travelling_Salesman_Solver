#pragma once

#include <vector>

namespace atspSolver
{
	// Graph implementation with an adjacency matrix
	class Graph final
	{
	public:
		explicit Graph(int numberOfNodes = 1);
		Graph(const double* adjacencyMatrix, int numberOfNodes = 1);
		~Graph() = default;
		Graph(const Graph& graph) = default;
		Graph& operator=(const Graph& graph) = default;
		Graph(Graph&& graph) noexcept = default;
		Graph& operator=(Graph&& graph) noexcept = default;

		double operator()(int row, int col) const;
		double operator[](int index) const;
		Graph operator+(const Graph& graph) const;
		int getNumberOfNodes() const;
		const double* data() const;
		void display() const;

	private:
		int numberOfNodes_;
		std::vector<double> adjacencyMatrix_;
		void generateGraph();
	};
}
