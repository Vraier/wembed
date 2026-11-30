#pragma once

#include <functional>

#include "Graph.hpp"
#include "Toolkit.hpp"

class GraphAlgo {
   public:

    static int getNumberOfConnectedComponents(const Graph &g);
    static bool isConnected(const Graph &g);

    static Graph getLargestComponent(const Graph &g);

    /**
     * Mapping from the new node id to the old node ids
     */
    static std::pair<Graph, std::vector<NodeId>> getLargestComponentWithMapping(const Graph &g);

    /**
     * returns the connected components of a graph
     * the first array gives the id of the connected component of a node.
     * the second array gives the size of the connected component.
     */
    static std::pair<std::vector<int>, std::vector<int>> calculateComponentId(const Graph &g);
    /**
     * returns a new graph the only contains the larges connected component of the given graph.
     * The indices of the new graph are mapped to fit between 0..newSize
     */
    //static Graph getLargestComponent(Graph &unconnected);

    /**
     * returns a new graph that contracts the nodes in g according to the mapping in clusterId
     */
    static std::pair<Graph, std::vector<EdgeId>> coarsenGraph(const Graph &g, const std::vector<NodeId> &clusterId);

    static std::function<double(NodeId, NodeId)> uniformEdgeWeightFunc() {
        return []([[maybe_unused]]NodeId a, [[maybe_unused]]NodeId b) -> double {
            return 1.0;
        };
    }

    static std::function<double(NodeId, NodeId)> vertexWeightFunc(Graph& g, double embDim) {
        return [&g, embDim](const NodeId a, const NodeId b) -> double {
            const double totalDeg = 2.0 * g.getNumEdges();
            const double wa = g.getNumNeighbors(a) / totalDeg;
            const double wb = g.getNumNeighbors(b) / totalDeg;
            return Toolkit::myPow(wa * wb, 1.0 / embDim);
        };
    }

    /**
     * Calculates the length of a shortest path from origin to all other nodes
     */
    static std::vector<double> calculateShortestPaths(const Graph &g, NodeId origin,
                                                   const std::function<double(NodeId, NodeId)>& weightFunc
                                                    = uniformEdgeWeightFunc());

    /**
     * Calculates the distance of the shortest path between all pairs of nodes
     */
    static std::vector<std::vector<double>> calculateAllPairShortestPaths(const Graph &g,
                                                                const std::function<double(NodeId, NodeId)>& weightFunc
                                                                    = uniformEdgeWeightFunc());
};
