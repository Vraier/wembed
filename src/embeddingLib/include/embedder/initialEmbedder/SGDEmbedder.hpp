#pragma once


#include <cassert>
#include <cmath>

#include "InitialEmbedderInterface.hpp"

class SGDEmbedder : public InitialEmbedderInterface {
    //TODO: think about cutting the number of member variables for memory sake
    size_t numberAnchors;
    std::vector<NodeId> anchors;
    std::vector<NodeId> sortedAnchors;
    std::vector<std::vector<double>> distanceFromAnchors;
    std::vector<std::vector<double>> anchorEmb;
    std::vector<std::pair<NodeId, NodeId>> anchorPairs;

    void computeCornerNodes();
    void embedAnchors();
    void embedNode(NodeId node);

    static inline std::vector<double> directionalVector(const std::vector<double>& start, const std::vector<double>& dest) {
        assert(start.size() == dest.size());
        std::vector<double> result(start.size());
        for (size_t i = 0; i < start.size(); i++) {
            result[i] = dest[i] - start[i];
        }
        return result;
    }

    static inline double length(const std::vector<double>& vec) {
        double sum = 0.0;
        for (const double i : vec) {
            sum += i * i;
        }
        return std::sqrt(sum);
    }

public:
    explicit SGDEmbedder(const Graph& graph, const EmbedderOptions& opts)
                : InitialEmbedderInterface(graph, opts) {
        if (opts.anchorNodes < opts.embeddingDimension + 1) {
            numberAnchors = opts.embeddingDimension + 1;
        } else {
            numberAnchors = opts.anchorNodes;
        }
        anchors = std::vector<NodeId>(numberAnchors);
        sortedAnchors = std::vector<NodeId>(numberAnchors);
        distanceFromAnchors = std::vector<std::vector<double>>(numberAnchors);
        anchorEmb = std::vector(numberAnchors, std::vector<double>(opts.embeddingDimension));
        anchorPairs = std::vector<std::pair<NodeId, NodeId>>(numberAnchors * (numberAnchors - 1) / 2); // (n choose 2) pairs
    }

    ~SGDEmbedder() override = default;

    std::vector<std::vector<double>> getInitialEmbedding() override;
};