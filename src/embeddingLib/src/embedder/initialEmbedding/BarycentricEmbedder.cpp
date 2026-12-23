#include <random>

#include "BarycentricEmbedder.hpp"

#include <iostream>

#include "GraphAlgorithms.hpp"
#include "Rand.hpp"

std::vector<NodeId> BarycentricEmbedder::computeCornerNodes(std::vector<std::vector<double>>& distanceFromCorners) {

    const std::function<double(NodeId, NodeId)> weightF = GraphAlgo::vertexWeightFunc(this->graph, this->opts.embeddingDimension);
    std::vector<NodeId> corners;

    //First two corners are always the same
    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    std::vector<double> distances = GraphAlgo::calculateShortestPaths(this->graph, 0, weightF);
    timer->stopTiming("sssp");
    corners.push_back(static_cast<NodeId>(
                std::distance(distances.begin(), std::max_element(distances.begin(), distances.end()))));
    distances.clear();

    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    distanceFromCorners[0] = GraphAlgo::calculateShortestPaths(this->graph, corners[0], weightF);
    timer->stopTiming("sssp");
    corners.push_back(static_cast<NodeId>(
        std::distance(distanceFromCorners[0].begin(), std::max_element(distanceFromCorners[0].begin(), distanceFromCorners[0].end()))));

    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    distanceFromCorners[1] = GraphAlgo::calculateShortestPaths(this->graph, corners[1], weightF);
    timer->stopTiming("sssp");

    // Calculate further corners that maximize the minimum distance to other anchors
    for (size_t i = 2; i < numberAnchors; i++) {
        double maxMinDist = 0.0;
        NodeId newCorner = 0;
        for (NodeId v = 0; v < this->graph.getNumVertices(); v++) {
            if (std::ranges::find(corners, v) != corners.end()) {
                continue;
            }

            double minDist = std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < i; j++) {
                minDist = std::min(minDist, distanceFromCorners[j][v]);
            }

            if (minDist > maxMinDist) {
                maxMinDist = minDist;
                newCorner = v;
            }
        }
        corners.push_back(newCorner);
        timer->startTiming("sssp", "Computing Single Source Shortest Path");
        distanceFromCorners[i] = GraphAlgo::calculateShortestPaths(this->graph, newCorner, weightF);
        timer->stopTiming("sssp");
    }

    return corners;
}

void BarycentricEmbedder::embedAnchorsCircular(const std::vector<NodeId>& corners, [[maybe_unused]]const std::vector<std::vector<double> >& distances) {
    const double angleGap = 2. / static_cast<double>(numberAnchors);
    // loop over all corner points
    for (size_t i = 0; i < numberAnchors; i++) {
        initEmb[corners[i]][0] = std::cos(static_cast<double>(i) * angleGap * std::numbers::pi_v<double>);
        initEmb[corners[i]][1] = std::sin(static_cast<double>(i) * angleGap * std::numbers::pi_v<double>);
    }
}

void BarycentricEmbedder::embedAnchors(const std::vector<NodeId>& corners, const std::vector<std::vector<double>>& distances) {
    // stochastic Gradient Descent

    //initialize corner embeddings with random coordinates
    std::vector cornerEmb(corners.size(), std::vector<double>(opts.embeddingDimension));
    for (auto& corner : cornerEmb) {
        for (auto& coord : corner) {
            coord = Rand::randomDouble(-1.0, 1.0);
        }
    }

    //get all pairs
    std::vector<std::pair<NodeId, NodeId>> pairs;
    for (int v = 0; v < corners.size() - 1; v++) {
        for (int u = v + 1; u < corners.size(); u++) {
            pairs.emplace_back(v, u);
        }
    }

    std::vector<size_t> order(pairs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 gen;

    //compute min and max weight
    double wMin = std::numeric_limits<double>::infinity();
    double wMax = 0.0;
    for (auto& [fst, snd] : pairs) {
        const double dist = distances[fst][corners[snd]];
        if (dist < wMin) wMin = dist;
        if (dist > wMax) wMax = dist;
    }

    // max number of iterations
    constexpr size_t tMax = 15;
    constexpr double eps = 0.1;

    const double etaMax = 1. / wMin;
    const double etaMin = eps / wMax;
    const double lambda = std::log(etaMax / etaMin) / (static_cast<double>(tMax) - 1.0);

    for (size_t t = 0; t < tMax; t++) {
        const double eta = etaMax * std::exp(-1.0 * lambda * static_cast<double>(t));

        //get random order
        std::shuffle(order.begin(), order.end(), gen);

        // foreach corner pair in random order
        for (const unsigned long p : order) {
            const auto& [fst, snd] = pairs[p];
            const double graphDist = distances[fst][corners[snd]];
            const double weight = 1. / (graphDist * graphDist);
            const double mu = std::min(1.0, eta * weight);
            const std::vector<double> direction = directionalVector(cornerEmb[snd], cornerEmb[fst]);
            const double posDist = length(direction);
            const double factor = (posDist - graphDist) / (2.0 * posDist);
            for (size_t coord = 0; coord < opts.embeddingDimension; coord++) {
                // factor + direction is somehow better, but wrong
                const double r = factor * direction[coord];
                cornerEmb[fst][coord] -= mu * r;
                cornerEmb[snd][coord] += mu * r;
            }
        }
    }


    //copy corner embeddings to initEmb
    for (size_t v = 0; v < corners.size(); v++) {
        initEmb[corners[v]] = cornerEmb[v];
    }
}

void BarycentricEmbedder::computeBarycentricCoords(const std::vector<NodeId>& corners,
                                                   const std::vector<std::vector<double>>& distanceFromCorners) {
    for (int v = 0; v < this->graph.getNumVertices(); v++) {
        if (std::ranges::find(corners, v) != corners.end()) {
            continue;
        }

        std::vector<double> invDist(corners.size());
        double denom = 0.0;
        for (size_t c = 0; c < corners.size(); c++) {
            invDist[c] = 1. / Toolkit::myPow(distanceFromCorners[c][v], static_cast<double>(numberAnchors));
            denom += invDist[c];
        }

        std::vector<double> weights(corners.size());
        for (size_t c = 0; c < corners.size(); c++) {
            weights[c] = invDist[c] / denom;
        }

        double xCoord = 0.0;
        double yCoord = 0.0;
        for (size_t w = 0; w < weights.size(); w++) {
            xCoord += weights[w] * initEmb[corners[w]][0];
            yCoord += weights[w] * initEmb[corners[w]][1];
        }

        initEmb[v][0] = xCoord;
        initEmb[v][1] = yCoord;
    }
}

std::vector<std::vector<double> > BarycentricEmbedder::getInitialEmbedding() {

    if (initEmb.empty()) {
        initEmb = std::vector(this->graph.getNumVertices(), std::vector<double>(this->opts.embeddingDimension, 0.0));

        std::vector<std::vector<double>> distanceFromCorners(numberAnchors);

        timer->startTiming("computeCorners", "Compute corner vertices");
        const std::vector<NodeId> corners = computeCornerNodes(distanceFromCorners);
        timer->stopTiming("computeCorners");

        timer->startTiming("EmbedAnchors", "Embed anchor points");
        embedAnchors(corners, distanceFromCorners);
        timer->stopTiming("EmbedAnchors");

        // Embed all other points
        timer->startTiming("computeBary", "Compute barycentric coords");
        computeBarycentricCoords(corners, distanceFromCorners);
        timer->stopTiming("computeBary");
    }

    return initEmb;
}


