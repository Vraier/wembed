#include <algorithm>
#include <stdexcept>

#include "EmbedderInterface.hpp"
#include "EmbedderOptions.hpp"
#include "EmbeddingIO.hpp"
#include "Graph.hpp"
#include "GraphIO.hpp"
#include "LabelPropagation.hpp"
#include "LayeredEmbedder.hpp"
#include "WembedEmbedder.hpp"
#include "Partitioner.hpp"
#include "Rand.hpp"
#include "Timings.hpp"

namespace impl {
    using EmbeddingGraph = ::Graph;
    using EmbedderInterface = ::EmbedderInterface;
}

#define _WEMBED_IS_IMPL
#include "wembed.h"


namespace wembed {

Graph::Graph(std::unique_ptr<impl::EmbeddingGraph>&& graph):
    _graph(std::move(graph)) { }

Graph::~Graph() = default;
Graph::Graph(Graph&& other) = default;
Graph& Graph::operator=(Graph&& other) = default;

NodeId Graph::getNumVertices() const {
    return _graph->getNumVertices();
}

EdgeId Graph::getNumEdges() const {
    return _graph->getNumEdges();
}

std::vector<EdgeId> Graph::getEdges(NodeId v) const {
    return _graph->getEdges(v);
}

std::vector<NodeId> Graph::getNeighbors(NodeId v) const {
    return _graph->getNeighbors(v);
}

int Graph::getNumNeighbors(NodeId v) const {
    return _graph->getNumNeighbors(v);
}

NodeId Graph::getEdgeTarget(EdgeId e) const {
    return _graph->getEdgeTarget(e);
}

bool Graph::areNeighbors(NodeId v, NodeId u) const {
    return _graph->areNeighbors(v, u);
}

std::vector<Edge> Graph::getEdgeList() const {
    std::vector<Edge> out;
    out.reserve(_graph->getNumEdges());
    const NodeId n = _graph->getNumVertices();
    for (NodeId v = 0; v < n; ++v) {
        for (NodeId u : _graph->getNeighbors(v)) {
            if (v < u) {
                out.push_back({v, u});
            }
        }
    }
    return out;
}

std::string Graph::toString() const {
    return _graph->toString();
}


Embedder::Embedder(std::unique_ptr<impl::EmbedderInterface>&& embedder):
    _embedder(std::move(embedder)) { }

Embedder::~Embedder() = default;
Embedder::Embedder(Embedder&& other) = default;
Embedder& Embedder::operator=(Embedder&& other) = default;

void Embedder::calculateStep() {
    _embedder->calculateStep();
}

bool Embedder::isFinished() const {
    return _embedder->isFinished();
}

void Embedder::calculateEmbedding() {
    _embedder->calculateEmbedding();
}

int32_t Embedder::getNumVertices() const {
    return static_cast<int32_t>(_embedder->getNumVertices());
}

int32_t Embedder::getEmbeddingDimension() const {
    return static_cast<int32_t>(_embedder->getEmbeddingDimension());
}

void Embedder::copyCoordinatesTo(double* out) const {
    _embedder->copyCoordinatesTo(out);
}

Graph Embedder::getCurrentGraph() const {
    auto graph = _embedder->getCurrentGraph();
    return Graph(std::make_unique<impl::EmbeddingGraph>(std::move(graph)));
}

std::vector<std::vector<double>> Embedder::getCoordinates() const {
    return _embedder->getCoordinates();
}

std::vector<double> Embedder::getWeights() const {
    return _embedder->getWeights();
}

void Embedder::setCoordinates(const std::vector<std::vector<double>>& coordinates) {
    _embedder->setCoordinates(coordinates);
}

void Embedder::setWeights(const std::vector<double>& weights) {
    _embedder->setWeights(weights);
}

std::vector<TimingResult> Embedder::getTimings() const {
    auto internal = _embedder->getTimings();
    std::vector<TimingResult> out;
    out.reserve(internal.size());
    for (const auto& t : internal) {
        out.push_back({static_cast<uint64_t>(t.depth), t.display_name, t.value});
    }
    return out;
}

Loss Embedder::getLoss() const {
    auto internal = _embedder->getLoss();
    return {internal.attractive, internal.repulsive, internal.total};
}

Progress Embedder::getProgress() const {
    const auto p = _embedder->getProgress();
    return {p.layer, p.numLayers, p.numVertices, p.iteration, p.expectedIterations,
            p.layerSeconds, p.etaSeconds, p.layerFinished};
}

double Embedder::getCurrentLearningRate() const {
    return _embedder->getCurrentLearningRate();
}

double Embedder::getLastRelDisplacement() const {
    return _embedder->getLastRelDisplacement();
}

double Embedder::getLastRelLossImprovement() const {
    return _embedder->getLastRelLossImprovement();
}

void Embedder::writeCoordinates(const std::string& filePath, bool writeWeights) const {
    if (writeWeights) {
        EmbeddingIO::writeCoordinates(filePath, _embedder->getCoordinates(), _embedder->getWeights());
    } else {
        EmbeddingIO::writeCoordinates(filePath, _embedder->getCoordinates());
    }
}

void Embedder::writeInitialCoordinates(const std::string& filePath, bool writeWeights) const {
    if (writeWeights) {
        EmbeddingIO::writeCoordinates(filePath, _embedder->getInitialCoordinates(), _embedder->getWeights());
    } else {
        EmbeddingIO::writeCoordinates(filePath, _embedder->getInitialCoordinates());
    }
}


static IndexType toInternalIndexType(SpatialIndex idx) {
    switch (idx) {
        case IndexKdTree: return IndexType::KdTree;
        case IndexSprk:   return IndexType::Sprk;
    }
    return IndexType::Sprk;
}

static ::OptimizerType toInternalOptimizerType(OptimizerType opt) {
    switch (opt) {
        case OptimizerSimple: return ::OptimizerType::Simple;
        case OptimizerAdam:   return ::OptimizerType::Adam;
    }
    return ::OptimizerType::Adam;
}

static InitialEmbType toInternalInitialEmbType(InitialEmbedder emb) {
    switch(emb) {
        case RandomInitialEmbedder: return InitialEmbType::RandomInitialEmbedder;
        case UniformInitialEmbedder: return InitialEmbType::UniformInitialEmbedder;
        case LayeredInitialEmbedder: return InitialEmbType::LayeredInitialEmbedder;
        case BarycentricInitialEmbedder: return InitialEmbType::BarycentricInitialEmbedder;
        case SGDInitialEmbedder : return InitialEmbType::SGDInitialEmbedder;
        default: return InitialEmbType::RandomInitialEmbedder;
    }
}

static LRScheduleType toInternalLRScheduleType(LRSchedule schedule) {
    switch (schedule) {
        case LRExponentialCooling: return LRScheduleType::ExponentialCooling;
        case LRLossAdaptive:       return LRScheduleType::LossAdaptive;
    }
    return LRScheduleType::ExponentialCooling;
}

static StopCriterionType toInternalStopCriterion(StopCriterion criterion) {
    switch (criterion) {
        case StopDisplacement: return StopCriterionType::Displacement;
        case StopLoss:         return StopCriterionType::Loss;
    }
    return StopCriterionType::Loss;
}

Embedder createEmbedder(const Graph& g, const Options& options) {
    EmbedderOptions opts;
    opts.embeddingDimension = options.embeddingDimension;
    opts.weightType = options.useUnitWeights ? WeightType::Unit : WeightType::Degree;
    opts.dimensionHint = options.dimensionHint;
    opts.indexType = toInternalIndexType(options.indexType);
    opts.initEmbType = toInternalInitialEmbType(options.initEmb);
    opts.anchorNodes = options.anchorNodes;
    opts.dynamicQueryBuffer = options.dynamicQueryBuffer;
    opts.centreScale = options.centreScale;
    opts.expansionStretch = options.expansionStretch;
    opts.optimizerType = toInternalOptimizerType(options.optimizerType);
    opts.maxIterations = options.maxIterations;
    opts.simpleOptMaxDisplacement = options.simpleOptMaxDisplacement;
    opts.lrScheduleType = toInternalLRScheduleType(options.lrSchedule);
    opts.learningRate = options.learningRate;
    opts.warmupSteps = options.warmupSteps;
    opts.lrCoolingFactor = options.lrCoolingFactor;
    opts.lrDecayFactor = options.lrDecayFactor;
    opts.lrDecayThreshold = options.lrDecayThreshold;
    opts.lrAdaptPatience = options.lrAdaptPatience;
    opts.lrGrowthFactor = options.lrGrowthFactor;
    opts.lrGrowthThreshold = options.lrGrowthThreshold;
    opts.stopCriterion = toInternalStopCriterion(options.stopCriterion);
    opts.stopDisplacementTol = options.stopDisplacementTol;
    opts.stopDisplacementPatience = options.stopDisplacementPatience;
    opts.stopLossTol = options.stopLossTol;
    opts.stopLossPatience = options.stopLossPatience;

    const auto& graph = *g._graph;

    return Embedder(std::make_unique<WembedEmbedder>(graph, opts));
}

Graph graphFromEdges(const std::vector<Edge>& edges, NodeId numVertices) {
    std::map<int, std::set<int>> neighbors;
    for (const auto& e : edges) {
        neighbors[e.src].insert(e.dst);
    }
    if (numVertices > 0) {
        // the graph gets (largest key + 1) vertices, an empty entry is enough to make it large enough
        neighbors[numVertices - 1];
    }
    return Graph(std::make_unique<impl::EmbeddingGraph>(neighbors));
}

Graph graphFromNeighborhoods(const std::vector<EdgeId>& offsets, const std::vector<NodeId>& neighbors) {
    if (offsets.empty() || offsets.front() != 0 || static_cast<size_t>(offsets.back()) != neighbors.size() ||
        !std::is_sorted(offsets.begin(), offsets.end())) {
        throw std::invalid_argument("offsets must start at 0, never decrease and end at neighbors.size() = " +
                                    std::to_string(neighbors.size()));
    }
    const auto n = static_cast<NodeId>(offsets.size() - 1);
    std::map<int, std::set<int>> adjacency;
    for (NodeId v = 0; v < n; ++v) {
        auto& adjacent = adjacency[v];
        for (EdgeId i = offsets[v]; i < offsets[v + 1]; ++i) {
            const NodeId u = neighbors[i];
            if (u < 0 || u >= n) {
                throw std::invalid_argument("neighbor " + std::to_string(u) + " of vertex " + std::to_string(v) +
                                            " is not in [0, " + std::to_string(n) + ")");
            }
            adjacent.insert(u);
        }
    }
    return Graph(std::make_unique<impl::EmbeddingGraph>(adjacency));
}

Graph graphFromEdgeListFile(const std::string& filePath,
                            const std::string& comment,
                            const std::string& delimiter) {
    auto graph = GraphIO::readEdgeList(filePath, comment, delimiter);
    return Graph(std::make_unique<impl::EmbeddingGraph>(std::move(graph)));
}

std::vector<std::vector<double>> readCoordinatesFromFile(const std::string& filePath,
                                                          const std::string& comment,
                                                          const std::string& delimiter) {
    return EmbeddingIO::readCoordinatesFromFile(filePath, comment, delimiter);
}

std::string timingsToString(const std::vector<TimingResult>& timings) {
    std::vector<util::TimingResult> internal;
    internal.reserve(timings.size());
    for (const auto& t : timings) {
        internal.push_back({static_cast<size_t>(t.depth), t.displayName, t.value});
    }
    return util::timingsToStringRepresentation(internal);
}

void setSeed(int seed) {
    Rand::setSeed(seed);
}

}  // namespace wembed
