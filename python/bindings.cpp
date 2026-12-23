#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "wembed.h"

#define STRINGIFY(x) #x
#define MACRO_STRINGIFY(x) STRINGIFY(x)

namespace py = pybind11;

PYBIND11_MODULE(wembed, m) {
    m.doc() = "WEmbed: weighted low-dimensional graph embeddings";

    py::enum_<wembed::SpatialIndex>(m, "SpatialIndex")
        .value("IndexKdTree", wembed::IndexKdTree)
        .value("IndexSprk", wembed::IndexSprk)
        .export_values();

    py::enum_<wembed::InitialEmbedder>(m, "InitialEmbedder")
    .value("RandomInitialEmbedder", wembed::RandomInitialEmbedder)
    .value("UniformInitialEmbedder", wembed::UniformInitialEmbedder)
    .value("LayeredInitialEmbedder", wembed::LayeredInitialEmbedder)
    .value("BarycentricInitialEmbedder", wembed::BarycentricInitialEmbedder)
    .value("SGDInitialEmbedder", wembed::SGDInitialEmbedder)
    .export_values();

    py::enum_<wembed::OptimizerType>(m, "OptimizerType")
        .value("OptimizerSimple", wembed::OptimizerSimple)
        .value("OptimizerAdam", wembed::OptimizerAdam)
        .export_values();

    py::enum_<wembed::LRSchedule>(m, "LRSchedule")
        .value("LRExponentialCooling", wembed::LRExponentialCooling)
        .value("LRLossAdaptive", wembed::LRLossAdaptive)
        .export_values();

    py::enum_<wembed::StopCriterion>(m, "StopCriterion")
        .value("StopDisplacement", wembed::StopDisplacement)
        .value("StopLoss", wembed::StopLoss)
        .export_values();

    py::class_<wembed::Edge>(m, "Edge")
        .def(py::init<wembed::NodeId, wembed::NodeId>(), py::arg("src"), py::arg("dst"))
        .def_readwrite("src", &wembed::Edge::src)
        .def_readwrite("dst", &wembed::Edge::dst)
        .def("__repr__", [](const wembed::Edge& e) {
            return "Edge(" + std::to_string(e.src) + ", " + std::to_string(e.dst) + ")";
        });

    py::class_<wembed::TimingResult>(m, "TimingResult")
        .def_readonly("depth", &wembed::TimingResult::depth)
        .def_readonly("display_name", &wembed::TimingResult::displayName)
        .def_readonly("value", &wembed::TimingResult::value);

    py::class_<wembed::Loss>(m, "Loss")
        .def_readonly("attractive", &wembed::Loss::attractive)
        .def_readonly("repulsive", &wembed::Loss::repulsive)
        .def_readonly("total", &wembed::Loss::total)
        .def("__repr__", [](const wembed::Loss& l) {
            return "Loss(attractive=" + std::to_string(l.attractive) +
                   ", repulsive=" + std::to_string(l.repulsive) +
                   ", total=" + std::to_string(l.total) + ")";
        });

    py::class_<wembed::Progress>(m, "Progress")
        .def_readonly("layer", &wembed::Progress::layer)
        .def_readonly("numLayers", &wembed::Progress::numLayers)
        .def_readonly("numVertices", &wembed::Progress::numVertices)
        .def_readonly("iteration", &wembed::Progress::iteration)
        .def_readonly("expectedIterations", &wembed::Progress::expectedIterations)
        .def_readonly("layerSeconds", &wembed::Progress::layerSeconds)
        .def_readonly("etaSeconds", &wembed::Progress::etaSeconds)
        .def_readonly("layerFinished", &wembed::Progress::layerFinished)
        .def("__repr__", [](const wembed::Progress& p) {
            return "Progress(layer=" + std::to_string(p.layer) + ", numLayers=" + std::to_string(p.numLayers) +
                   ", iteration=" + std::to_string(p.iteration) +
                   ", expectedIterations=" + std::to_string(p.expectedIterations) +
                   ", etaSeconds=" + std::to_string(p.etaSeconds) + ")";
        });

    py::class_<wembed::Options>(m, "Options")
        .def(py::init<>())
        .def_readwrite("embeddingDimension", &wembed::Options::embeddingDimension)
        .def_readwrite("useUnitWeights", &wembed::Options::useUnitWeights)
        .def_readwrite("dimensionHint", &wembed::Options::dimensionHint)
        .def_readwrite("initialEmbedder", &wembed::Options::initEmb)
        .def_readwrite("anchorNodes", &wembed::Options::anchorNodes)
        .def_readwrite("indexType", &wembed::Options::indexType)
        .def_readwrite("dynamicQueryBuffer", &wembed::Options::dynamicQueryBuffer)
        .def_readwrite("centreScale", &wembed::Options::centreScale)
        .def_readwrite("expansionStretch", &wembed::Options::expansionStretch)
        .def_readwrite("optimizerType", &wembed::Options::optimizerType)
        .def_readwrite("maxIterations", &wembed::Options::maxIterations)
        .def_readwrite("simpleOptMaxDisplacement", &wembed::Options::simpleOptMaxDisplacement)
        .def_readwrite("lrSchedule", &wembed::Options::lrSchedule)
        .def_readwrite("learningRate", &wembed::Options::learningRate)
        .def_readwrite("warmupSteps", &wembed::Options::warmupSteps)
        .def_readwrite("lrCoolingFactor", &wembed::Options::lrCoolingFactor)
        .def_readwrite("lrDecayFactor", &wembed::Options::lrDecayFactor)
        .def_readwrite("lrDecayThreshold", &wembed::Options::lrDecayThreshold)
        .def_readwrite("lrAdaptPatience", &wembed::Options::lrAdaptPatience)
        .def_readwrite("lrGrowthFactor", &wembed::Options::lrGrowthFactor)
        .def_readwrite("lrGrowthThreshold", &wembed::Options::lrGrowthThreshold)
        .def_readwrite("stopCriterion", &wembed::Options::stopCriterion)
        .def_readwrite("stopDisplacementTol", &wembed::Options::stopDisplacementTol)
        .def_readwrite("stopDisplacementPatience", &wembed::Options::stopDisplacementPatience)
        .def_readwrite("stopLossTol", &wembed::Options::stopLossTol)
        .def_readwrite("stopLossPatience", &wembed::Options::stopLossPatience);

    py::class_<wembed::Graph>(m, "Graph")
        .def("getNumVertices", &wembed::Graph::getNumVertices)
        .def("getNumEdges", &wembed::Graph::getNumEdges)
        .def("getEdges", &wembed::Graph::getEdges)
        .def("getNeighbors", &wembed::Graph::getNeighbors)
        .def("getNumNeighbors", &wembed::Graph::getNumNeighbors)
        .def("getEdgeTarget", &wembed::Graph::getEdgeTarget)
        .def("areNeighbors", &wembed::Graph::areNeighbors)
        .def("getEdgeList", &wembed::Graph::getEdgeList)
        .def("__repr__", &wembed::Graph::toString);

    py::class_<wembed::Embedder>(m, "Embedder")
        .def("calculateStep", &wembed::Embedder::calculateStep)
        .def("isFinished", &wembed::Embedder::isFinished)
        .def("calculateEmbedding", &wembed::Embedder::calculateEmbedding)
        .def("getNumVertices", &wembed::Embedder::getNumVertices)
        .def("getEmbeddingDimension", &wembed::Embedder::getEmbeddingDimension)
        .def("getCurrentGraph", &wembed::Embedder::getCurrentGraph)
        .def("getCoordinates", &wembed::Embedder::getCoordinates)
        .def("getWeights", &wembed::Embedder::getWeights)
        .def("setCoordinates", &wembed::Embedder::setCoordinates)
        .def("setWeights", &wembed::Embedder::setWeights)
        .def("getTimings", &wembed::Embedder::getTimings)
        .def("getLoss", &wembed::Embedder::getLoss)
        .def("getProgress", &wembed::Embedder::getProgress)
        .def("getCurrentLearningRate", &wembed::Embedder::getCurrentLearningRate)
        .def("getLastRelDisplacement", &wembed::Embedder::getLastRelDisplacement)
        .def("getLastRelLossImprovement", &wembed::Embedder::getLastRelLossImprovement)
        .def("writeCoordinates", &wembed::Embedder::writeCoordinates,
             py::arg("filePath"), py::arg("writeWeights") = true);

    m.def("createEmbedder", &wembed::createEmbedder, py::arg("graph"), py::arg("options"));
    m.def("graphFromEdges", &wembed::graphFromEdges, py::arg("edges"), py::arg("numVertices") = 0);
    m.def("graphFromNeighborhoods", &wembed::graphFromNeighborhoods, py::arg("offsets"), py::arg("neighbors"));
    m.def("graphFromEdgeListFile", &wembed::graphFromEdgeListFile,
          py::arg("filePath"), py::arg("comment") = "#", py::arg("delimiter") = " ");
    m.def("readCoordinatesFromFile", &wembed::readCoordinatesFromFile,
          py::arg("filePath"), py::arg("comment") = "%", py::arg("delimiter") = ",");
    m.def("timingsToString", &wembed::timingsToString, py::arg("timings"));
    m.def("setSeed", &wembed::setSeed, py::arg("seed"));

#ifdef VERSION_INFO
    m.attr("__version__") = MACRO_STRINGIFY(VERSION_INFO);
#else
    m.attr("__version__") = "dev";
#endif
}
