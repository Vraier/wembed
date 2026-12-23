#include "SGDEmbedder.hpp"

#include <random>

#include "GraphAlgorithms.hpp"
#include "Rand.hpp"

void SGDEmbedder::computeCornerNodes() {

    const std::function<double(NodeId, NodeId)> weightF = GraphAlgo::vertexWeightFunc(this->graph, this->opts.embeddingDimension);

    //First two corners are always the same
    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    std::vector<double> distances = GraphAlgo::calculateShortestPaths(this->graph, 0, weightF);
    timer->stopTiming("sssp");
    anchors[0] = static_cast<NodeId>(
                std::distance(distances.begin(), std::max_element(distances.begin(), distances.end())));
    distances.clear();

    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    distanceFromAnchors[0] = GraphAlgo::calculateShortestPaths(this->graph, anchors[0], weightF);
    timer->stopTiming("sssp");
    anchors[1] = static_cast<NodeId>(std::distance(
        distanceFromAnchors[0].begin(),
        std::ranges::max_element(distanceFromAnchors[0])));

    timer->startTiming("sssp", "Computing Single Source Shortest Path");
    distanceFromAnchors[1] = GraphAlgo::calculateShortestPaths(this->graph, anchors[1], weightF);
    timer->stopTiming("sssp");

    // Calculate further corners that maximize minimum distance to all other corners
    for (size_t i = 2; i < numberAnchors; i++) {
        double maxMinDist = 0.0;
        NodeId newCorner = 0;
        for (NodeId v = 0; v < this->graph.getNumVertices(); v++) {
            if (std::ranges::find(anchors, v) != anchors.end()) {
                continue;
            }

            double minDist = std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < i; j++) {
                minDist = std::min(minDist, distanceFromAnchors[j][v]);
            }

            if (minDist > maxMinDist) {
                maxMinDist = minDist;
                newCorner = v;
            }
        }

        anchors[i] = newCorner;
        timer->startTiming("sssp", "Computing Single Source Shortest Path");
        distanceFromAnchors[i] = GraphAlgo::calculateShortestPaths(this->graph, newCorner, weightF);
        timer->stopTiming("sssp");
    }

    sortedAnchors = anchors;
    std::ranges::sort(sortedAnchors);

    std::vector<std::pair<NodeId, NodeId>> pairs;
    for (int v = 0; v < numberAnchors - 1; v++) {
        for (int u = v + 1; u < numberAnchors; u++) {
            pairs.emplace_back(v, u);
        }
    }
    anchorPairs = pairs;
}

void SGDEmbedder::embedAnchors() {
    // stochastic Gradient Descent

    //initialize corner embeddings with random coordinates
    for (auto& corner : anchorEmb) {
        for (auto& coord : corner) {
            coord = Rand::randomDouble(-1.0, 1.0);
        }
    }

    //get all pairs
    const std::vector<std::pair<NodeId, NodeId>>& pairs = this->anchorPairs;

    std::vector<size_t> order(pairs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 gen;

    //compute min and max weight
    double wMin = std::numeric_limits<double>::infinity();
    double wMax = 0.0;
    for (auto& [fst, snd] : pairs) {
        const double dist = distanceFromAnchors[fst][anchors[snd]];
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
        std::ranges::shuffle(order, gen);

        // foreach corner pair in random order
        for (const unsigned long p : order) {
            const auto& [fst, snd] = pairs[p];
            const double graphDist = distanceFromAnchors[fst][anchors[snd]];
            const double weight = 1. / (graphDist * graphDist);
            const double mu = std::min(1.0, eta * weight);
            const std::vector<double> direction = directionalVector(anchorEmb[snd], anchorEmb[fst]);
            const double posDist = length(direction);
            const double factor = (posDist - graphDist) / (2.0 * posDist);
            for (size_t coord = 0; coord < opts.embeddingDimension; coord++) {
                // factor + direction is somehow better, but wrong
                const double r = factor * direction[coord];
                anchorEmb[fst][coord] -= mu * r;
                anchorEmb[snd][coord] += mu * r;
            }
        }
    }


    //copy corner embeddings to initEmb
    for (size_t v = 0; v < anchors.size(); v++) {
        initEmb[anchors[v]] = anchorEmb[v];
    }
}

void SGDEmbedder::embedNode(const NodeId node) {
    //check if it is a corner node
    if (std::ranges::find(anchors, node) != anchors.end()) {
        return;
    }

    std::vector<NodeId> localNodes = this->anchors;
    localNodes.push_back(node);

    //initialize position of new node
    std::vector<std::vector<double>> emb = anchorEmb;
    emb.emplace_back(opts.embeddingDimension);
    for (size_t d = 0; d < opts.embeddingDimension; d++) {
        emb.back()[d] = Rand::randomDouble(-1, 1);
    }

    //generate all pairs (can be preinitialized)
    std::vector<std::pair<NodeId, NodeId>> pairs = anchorPairs;
    for (size_t v = 0; v < numberAnchors; v++) {
        pairs.emplace_back(v, numberAnchors);
    }

    std::vector<size_t> order(pairs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 gen;

    //compute min and max weight
    double wMin = std::numeric_limits<double>::infinity();
    double wMax = 0.0;
    for (auto& [fst, snd] : pairs) {
        const double dist = distanceFromAnchors[fst][localNodes[snd]];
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
        std::ranges::shuffle(order, gen);

        // foreach corner pair in random order
        for (const unsigned long p : order) {
            const auto& [fst, snd] = pairs[p];
            const double graphDist = distanceFromAnchors[fst][localNodes[snd]];
            const double weight = 1. / (graphDist * graphDist);
            const double mu = std::min(1.0, eta * weight);
            const std::vector<double> direction = directionalVector(emb[snd], emb[fst]);
            const double posDist = length(direction);
            const double factor = (posDist - graphDist) / (2.0 * posDist);
            for (size_t coord = 0; coord < opts.embeddingDimension; coord++) {
                // factor + direction is somehow better, but wrong
                const double r = factor * direction[coord];
                emb[fst][coord] -= mu * r;
                emb[snd][coord] += mu * r;
            }
        }
    }

    //Copy computed embedding
    initEmb[node] = emb.back();

}

std::vector<std::vector<double>> SGDEmbedder::getInitialEmbedding() {
    if (initEmb.empty()) {
        initEmb = std::vector(this->graph.getNumVertices(), std::vector<double>(this->opts.embeddingDimension, 0.0));

        timer->startTiming("computeCorners", "Compute corner vertices");
        computeCornerNodes();
        timer->stopTiming("computeCorners");

        timer->startTiming("EmbedAnchors", "Embed anchor points");
        embedAnchors();
        timer->stopTiming("EmbedAnchors");

        // Embed all other points
        timer->startTiming("embedNodes", "Embed remaining nodes");
#pragma omp parallel for default(none) schedule(static)
        for (int v = 0; v < graph.getNumVertices(); v++) {
            embedNode(v);
        }
        timer->stopTiming("embedNodes");
    }

    return initEmb;
}