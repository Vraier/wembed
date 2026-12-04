#pragma once
#include <cassert>

#include "InitialEmbedderInterface.hpp"
#include "Toolkit.hpp"

class BarycentricEmbedder : public InitialEmbedderInterface {
    size_t numberAnchors;

    std::vector<NodeId> computeCornerNodes(std::vector<std::vector<double>>& distanceFromCorners);
    void embedAnchorsCircular(const std::vector<NodeId>& corners, const std::vector<std::vector<double>>& distances);
    void embedAnchors(const std::vector<NodeId>& corners, const std::vector<std::vector<double>>& distances);
    void computeBarycentricCoords(const std::vector<NodeId>& corners,
                                  const std::vector<std::vector<double>>& distanceFromCorners);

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
    explicit BarycentricEmbedder(const Graph& graph, const EmbedderOptions& opts)
                : InitialEmbedderInterface(graph, opts) {
        if (opts.anchorNodes < opts.embeddingDimension + 1) {
            numberAnchors = opts.embeddingDimension + 1;
        } else {
            numberAnchors = opts.anchorNodes;
        }
    }

    ~BarycentricEmbedder() override = default;

    std::vector<std::vector<double>> getInitialEmbedding() override;
};
