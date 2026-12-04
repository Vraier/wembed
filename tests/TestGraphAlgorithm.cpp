#include <gtest/gtest.h>

#include "Graph.hpp"
#include "GraphAlgorithms.hpp"
#include "Macros.hpp"

// test for calculating the connected components of a graph
TEST(GraphAlgorithm, ConnectedComponents) {
    std::map<int, std::set<int>> map;
    map[0] = {1};
    map[1] = {0, 2};
    map[2] = {1};
    map[3] = {4};
    map[4] = {3};

    Graph g(map);

    auto result = GraphAlgo::calculateComponentId(g);
    auto componentId = result.first;
    auto componentSize = result.second;

    EXPECT_EQ(componentId[0], 0);
    EXPECT_EQ(componentId[1], 0);
    EXPECT_EQ(componentId[2], 0);
    EXPECT_EQ(componentId[3], 1);
    EXPECT_EQ(componentId[4], 1);

    EXPECT_EQ(componentSize[0], 3);
    EXPECT_EQ(componentSize[1], 2);
}

// test for coarsening a graph
TEST(GraphAlgorithm, Coarsening) {
    std::map<int, std::set<int>> map;
    map[0] = {1, 2};
    map[1] = {0, 2};
    map[2] = {0, 1, 3, 4};
    map[3] = {2};
    map[4] = {2, 5, 6};
    map[5] = {4, 6};
    map[6] = {5, 4};

    Graph g(map);

    std::vector<NodeId> clusterId = {0, 0, 1, 2, 3, 3, 3};  // coarsen 0,1 and 4,5,6

    auto result = GraphAlgo::coarsenGraph(g, clusterId);
    Graph coarsened = result.first;
    std::vector<EdgeId> edgeMap = result.second;

    EXPECT_EQ(coarsened.getNumVertices(), 4);
    EXPECT_EQ(coarsened.getNumEdges(), 3);

    EXPECT_EQ(coarsened.getNumNeighbors(0), 1);
    EXPECT_EQ(coarsened.getNumNeighbors(1), 3);
    EXPECT_EQ(coarsened.getNumNeighbors(2), 1);
    EXPECT_EQ(coarsened.getNumNeighbors(3), 1);

    for (NodeId v = 0; v < g.getNumVertices(); v++) {
        for (EdgeId e : g.getEdges(v)) {
            NodeId u = g.getEdgeTarget(e);
            if (clusterId[v] != clusterId[u]) {
                ASSERT_NE(edgeMap[e], -1);
                ASSERT_LE(edgeMap[e], coarsened.getNumEdges() * 2);

                EXPECT_EQ(coarsened.getEdgeTarget(edgeMap[e]), clusterId[u]) << g.toString() + " " + coarsened.toString();
                EXPECT_TRUE(coarsened.areNeighbors(clusterId[v], clusterId[u]));
            } else {
                EXPECT_EQ(edgeMap[e], -1);
                EXPECT_FALSE(coarsened.areNeighbors(clusterId[v], clusterId[u]));
            }
        }
    }
}

// calculate shortest paths
TEST(GraphAlgorithm, ShortestPaths) {
    std::map<int, std::set<int>> map;
    map[0] = {1, 2};
    map[1] = {0, 2};
    map[2] = {0, 1, 3, 4};
    map[3] = {2};
    map[4] = {2, 5, 6};
    map[5] = {4, 6};
    map[6] = {5, 4};

    Graph g(map);

    std::vector<double> shortestPaths = GraphAlgo::calculateShortestPaths(g, 0, GraphAlgo::uniformEdgeWeightFunc());

    EXPECT_DOUBLE_EQ(shortestPaths[0], 0.);
    EXPECT_DOUBLE_EQ(shortestPaths[1], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths[2], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths[3], 2.);
    EXPECT_DOUBLE_EQ(shortestPaths[4], 2.);
    EXPECT_DOUBLE_EQ(shortestPaths[5], 3.);
    EXPECT_DOUBLE_EQ(shortestPaths[6], 3.);

    std::vector<double> shortestPaths2 = GraphAlgo::calculateShortestPaths(g, 2, GraphAlgo::uniformEdgeWeightFunc());

    EXPECT_DOUBLE_EQ(shortestPaths2[0], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths2[1], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths2[2], 0.);
    EXPECT_DOUBLE_EQ(shortestPaths2[3], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths2[4], 1.);
    EXPECT_DOUBLE_EQ(shortestPaths2[5], 2.);
    EXPECT_DOUBLE_EQ(shortestPaths2[6], 2.);

    std::vector<double> shortestPaths3 = GraphAlgo::calculateShortestPaths(g, 1, GraphAlgo::vertexWeightFunc(g, 2));

    const double sqrt3 = std::sqrt(3.0);
    const double sqrt32 = std::sqrt(32.0);
    const double sqrt128 = std::sqrt(128.0);

    EXPECT_DOUBLE_EQ(shortestPaths3[0], 0.125);
    EXPECT_DOUBLE_EQ(shortestPaths3[1], 0.);
    EXPECT_DOUBLE_EQ(shortestPaths3[2], 1. / sqrt32);
    EXPECT_DOUBLE_EQ(shortestPaths3[3], 1. / sqrt32 + 0.125);
    EXPECT_DOUBLE_EQ(shortestPaths3[4], sqrt3 / 8.0 + 1.0 / sqrt32);
    EXPECT_DOUBLE_EQ(shortestPaths3[5], sqrt3 / sqrt128 + sqrt3 / 8.0 + 1.0 / sqrt32);
    EXPECT_DOUBLE_EQ(shortestPaths3[6], sqrt3 / sqrt128 + sqrt3 / 8.0 + 1.0 / sqrt32);

    std::vector<double> shortestPaths4 = GraphAlgo::calculateShortestPaths(g, 5, GraphAlgo::vertexWeightFunc(g, 3));

    const double thirdro3 = Toolkit::myPow(3.0, 1.0 / 3.0);
    const double thirdro32 = Toolkit::myPow(32.0, 1.0 / 3.0);
    const double thirdro128 = Toolkit::myPow(128.0, 1.0 / 3.0);

    EXPECT_DOUBLE_EQ(shortestPaths4[0], thirdro3 / thirdro128 + thirdro3 / 4.0 + 1.0 / thirdro32);
    EXPECT_DOUBLE_EQ(shortestPaths4[1], thirdro3 / thirdro128 + thirdro3 / 4.0 + 1.0 / thirdro32);
    EXPECT_DOUBLE_EQ(shortestPaths4[2], thirdro3 / thirdro128 + thirdro3 / 4.0);
    EXPECT_DOUBLE_EQ(shortestPaths4[3], thirdro3 / thirdro128 + thirdro3 / 4.0 + 0.25);
    EXPECT_DOUBLE_EQ(shortestPaths4[4], thirdro3 / thirdro128);
    EXPECT_DOUBLE_EQ(shortestPaths4[5], 0.0);
    EXPECT_DOUBLE_EQ(shortestPaths4[6], 0.25);
}