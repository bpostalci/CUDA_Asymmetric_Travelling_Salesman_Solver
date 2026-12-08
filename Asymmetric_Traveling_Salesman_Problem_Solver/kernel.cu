// Berat Postalcioglu
#include "Graph.cuh"
#include "Solver.cuh"
#include <iostream>

using namespace std;
using namespace atspSolver;

constexpr int NumberOfNodes = 5;

int main()
{
	cout << "Asymmetric Traveling Salesman Problem Solver with random weighted " << NumberOfNodes << " Nodes" << endl;
	cout << "~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~" << endl;

	Graph g1(NumberOfNodes);
	Graph g2 = g1;

	cout << endl;
	cout << "=== g1 adjacency matrix === " << endl;
	g1.display();
	cout << endl;
	cout << "=== g2 adjacency matrix === " << endl;
	g2.display();

	cout << endl;
	Graph g3 = g1 + g2;
	cout << "=== g3 adjacency matrix = (g1 + g2) === " << endl;
	g3.display();

	fullCycle optimalPath = findOptimalPath(g3);
	cout << endl;
	cout << "=== Optimal Path Found ===" << endl;
	optimalPath.display();

	return 0;
}
