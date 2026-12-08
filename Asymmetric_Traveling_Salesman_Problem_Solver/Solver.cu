#include "Solver.cuh"
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

namespace atspSolver
{
	namespace
	{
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
