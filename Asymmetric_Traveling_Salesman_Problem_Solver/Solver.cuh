#pragma once

#include "Graph.cuh"
#include <utility>
#include <vector>

namespace atspSolver
{
	struct fullCycle
	{
		fullCycle() : totalCost(0.0) {}
		fullCycle(std::vector<int> path, double totalCost) : path(std::move(path)), totalCost(totalCost) {}
		std::vector<int> path;
		double totalCost;
		void display() const;
	};

	double calculateCost(const std::vector<int>& v, const Graph& graph);

	// Exact GPU ATSP solver using CUDA parallel Held-Karp dynamic programming (supports up to 23 nodes).
	fullCycle findOptimalPath(const Graph& graph);

	// Exact CPU reference solver using backtracking over (n - 1)! tours.
	fullCycle findOptimalPathCpu(const Graph& graph);
}
