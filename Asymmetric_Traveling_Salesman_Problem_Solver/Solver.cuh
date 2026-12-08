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
	fullCycle findOptimalPath(const Graph& graph);
}
