// Berat Postalcioglu
#include "Graph.cuh"
#include "Solver.cuh"
#include <cstdlib>
#include <iostream>

using namespace std;
using namespace atspSolver;

constexpr int DefaultNumberOfNodes = 20;

int main(int argc, char* argv[])
{
	int numberOfNodes = DefaultNumberOfNodes;
	if (argc > 1)
	{
		numberOfNodes = std::atoi(argv[1]);
		if (numberOfNodes <= 0)
		{
			cerr << "Usage: " << argv[0] << " [number_of_nodes (1..23)]" << endl;
			return 1;
		}
	}

	cout << "CUDA Asymmetric Traveling Salesman Problem Solver with random weighted " << numberOfNodes << " Nodes" << endl;
	cout << "~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~" << endl;

	Graph g1(numberOfNodes);
	Graph g2 = g1;

	if (numberOfNodes <= 8)
	{
		cout << endl;
		cout << "=== g1 adjacency matrix === " << endl;
		g1.display();
		cout << endl;
		cout << "=== g2 adjacency matrix === " << endl;
		g2.display();
	}

	cout << endl;
	Graph g3 = g1 + g2;
	if (numberOfNodes <= 8)
	{
		cout << "=== g3 adjacency matrix = (g1 + g2) === " << endl;
		g3.display();
	}

	fullCycle optimalPath = findOptimalPath(g3);
	cout << endl;
	cout << "=== Optimal Path Found (GPU Held-Karp) ===" << endl;
	optimalPath.display();

	return 0;
}
