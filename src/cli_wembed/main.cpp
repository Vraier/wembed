#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "Options.hpp"
#include "wembed.h"

void addOptions(CLI::App& app, Options& opts);

namespace {

constexpr std::chrono::seconds progressInterval{30};

std::string formatSeconds(double seconds) {
    const long s = std::lround(seconds);
    std::ostringstream out;
    out << std::setfill('0');
    if (s >= 3600) {
        out << s / 3600 << "h" << std::setw(2) << (s % 3600) / 60 << "m";
    } else if (s >= 60) {
        out << s / 60 << "m" << std::setw(2) << s % 60 << "s";
    } else {
        out << s << "s";
    }
    return out.str();
}

// the graph gets (largest id + 1) vertices, so gaps in the ids silently add vertices without edges
void warnAboutIsolatedVertices(const wembed::Graph& graph) {
    int isolated = 0;
    for (wembed::NodeId v = 0; v < graph.getNumVertices(); v++) {
        isolated += graph.getNumNeighbors(v) == 0;
    }
    if (isolated > 0) {
        std::cerr << "warning: " << isolated << " of " << graph.getNumVertices()
                  << " vertices have no edges (gaps in the vertex ids?)" << std::endl;
    }
}

void printLayerSummary(const wembed::Progress& p, const wembed::Embedder& embedder, int maxIterations) {
    std::cerr << "Layer summary: layer=" << p.layer << " n=" << p.numVertices << " iterations=" << p.iteration
              << " expected=" << p.expectedIterations << " loss=" << embedder.getLoss().total << " lr=" << embedder.getCurrentLearningRate()
              << " stop=" << (p.iteration >= maxIterations ? "max_iterations" : "converged")
              << " time_s=" << p.layerSeconds << std::endl;
}

void printProgress(const wembed::Progress& p) {
    std::cerr << "Progress:";
    if (p.numLayers > 1) {
        std::cerr << " layer " << p.layer << " (n=" << p.numVertices << "),";
    }
    std::cerr << " iteration " << p.iteration;
    if (p.expectedIterations >= 0) {
        std::cerr << " of ~" << p.expectedIterations;
    }
    if (p.etaSeconds >= 0.0) {
        std::cerr << ", ETA " << formatSeconds(p.etaSeconds);
    }
    std::cerr << std::endl;
}

// steps through the embedding, reports every layer and the progress, and optionally writes
// one csv row per iteration
void runEmbedding(wembed::Embedder& embedder, int maxIterations, const std::string& tracePath) {
    std::ofstream trace;
    if (!tracePath.empty()) {
        trace.open(tracePath);
        if (!trace) {
            throw std::runtime_error("could not open trace file " + tracePath);
        }
        trace << std::setprecision(12);
        trace << "iteration,elapsed_ms,num_vertices,loss_attract,loss_repel,loss_total,learning_rate,"
                 "rel_displacement,rel_loss_improvement\n";
    }

    const auto start = std::chrono::steady_clock::now();
    auto lastReport = start;
    int iteration = 0;
    while (!embedder.isFinished()) {
        embedder.calculateStep();
        iteration++;
        const wembed::Progress progress = embedder.getProgress();
        const auto now = std::chrono::steady_clock::now();

        if (trace.is_open()) {
            const wembed::Loss loss = embedder.getLoss();
            trace << iteration << ',' << std::chrono::duration<double, std::milli>(now - start).count() << ','
                  << progress.numVertices << ',' << loss.attractive << ',' << loss.repulsive << ',' << loss.total
                  << ',' << embedder.getCurrentLearningRate() << ',' << embedder.getLastRelDisplacement() << ','
                  << embedder.getLastRelLossImprovement() << '\n';
        }
        if (progress.layerFinished) {
            printLayerSummary(progress, embedder, maxIterations);
        } else if (now - lastReport >= progressInterval) {
            printProgress(progress);
            lastReport = now;
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cerr << "Finished after " << iteration << " iterations in " << formatSeconds(seconds) << std::endl;
}

int run(int argc, char* argv[]) {
    CLI::App app("Embedder CLI");
    Options opts;
    addOptions(app, opts);
    CLI11_PARSE(app, argc, argv);

    if (opts.seed != -1) {
        wembed::setSeed(opts.seed);
    }

    wembed::Graph graph = wembed::graphFromEdgeListFile(opts.graphPath);
    warnAboutIsolatedVertices(graph);

    wembed::Embedder embedder = wembed::createEmbedder(graph, opts.embedderOptions);

    if (!opts.inputEmbeddingPath.empty()) {
        auto coords = wembed::readCoordinatesFromFile(
            opts.inputEmbeddingPath, opts.embeddingComment, opts.embeddingDelimiter);
        embedder.setCoordinates(coords);
    }

    runEmbedding(embedder, opts.embedderOptions.maxIterations, opts.tracePath);

    if (opts.showTimings) {
        std::cout << wembed::timingsToString(embedder.getTimings());
    }

    if (!opts.embeddingPath.empty()) {
        embedder.writeCoordinates(opts.embeddingPath);
    }

    if (!opts.initialEmbeddingPath.empty()) {
        embedder.writeInitialCoordinates(opts.initialEmbeddingPath);
    }
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
}

void addOptions(CLI::App& app, Options& opts) {
    wembed::Options& eo = opts.embedderOptions;

    const std::string io = "Input/Output";
    app.add_option("-i,--graph", opts.graphPath, "Path to an edge list")
        ->required()->check(CLI::ExistingFile)->group(io);
    app.add_option("-o,--embedding", opts.embeddingPath, "Path to the output embedding file")
        ->group(io);
    app.add_option("--init-coordinates", opts.inputEmbeddingPath,
                   "Path to a file containing initial coordinates. If empty, coordinates are initialized randomly.")
        ->group(io);
    app.add_option("--initial-embedding", opts.initialEmbeddingPath,
                    "Path to the output initial embedding file");
    app.add_flag("--timings", opts.showTimings, "Print timings after embedding")
        ->group(io);
    app.add_option("--trace", opts.tracePath,
                   "Path to a csv file. Writes iteration, wallclock time, graph size, loss and learning rate "
                   "for every step of the embedding.")
        ->group(io);

    const std::string embedding = "Embedding";
    app.add_option("--seed", opts.seed, "Seed used during embedding. '-1' uses time as seed")
        ->capture_default_str()->group(embedding);
    app.add_option("--initial-embedder", eo.initEmb, "Type of Initial Embedder used to get starting positions (0=Random; 1=Uniform; 2=Layered; 3=Barycentric; 4=SGD)")
        ->capture_default_str()->group(embedding);
    app.add_option("--anchor-nodes", eo.anchorNodes, "Number of anchor points for the barycentric and SGD embedder. Will always use at least dim + 1 anchors")
        ->capture_default_str()->group(embedding);
    app.add_option("--dim", eo.embeddingDimension, "Embedding dimension")
        ->capture_default_str()->group(embedding);
    app.add_option("--dim-hint", eo.dimensionHint, "Dimension hint. Negative values use dim as dimension hint.")
        ->capture_default_str()->group(embedding);
    app.add_flag("--unit-weights", eo.useUnitWeights, "Disable degree-based weights (use unit weights instead)")
        ->group(embedding);
    app.add_option("--index-type", eo.indexType, "Type of spatial index used for the embedding (0=KdTree: slower, always available; "
                   "1=Sprk: needs a build with Rust and 2 to 16 dimensions)")
        ->capture_default_str()->group(embedding);
    app.add_option("--dyn-buffer", eo.dynamicQueryBuffer,
                   "Additive slack added to repulsion query radii; the spatial index is only rebuilt once accumulated "
                   "node movement exceeds it. Negative = auto (3/dim), 0 = rebuild every iteration")
        ->capture_default_str()->group(embedding);
    app.add_option("--centre,--center", eo.centreScale,
                   "Strength of the centre-pull force. Useful for unconnected graphs (try 1e-4 to 1e-3). "
                   "Default 0 disables it.")
        ->capture_default_str()->group(embedding);
    app.add_option("--expansion", eo.expansionStretch,
                   "Determines how much the embedding is stretched during layer expansion.")
        ->capture_default_str()->group(embedding);
    app.add_option("--iterations", eo.maxIterations, "Maximum number of iterations")
        ->capture_default_str()->group(embedding);
    app.add_option("--optimizer", eo.optimizerType, "Gradient descent optimizer (0=Simple, 1=Adam)")
        ->capture_default_str()->group(embedding);
    app.add_option("--simple-max-displacement", eo.simpleOptMaxDisplacement,
                   "Per-step displacement cap for the Simple optimizer")
        ->capture_default_str()->group(embedding);

    const std::string schedule = "Learning rate schedule";
    app.add_option("--lr-schedule", eo.lrSchedule,
                   "Learning rate schedule (0=ExponentialCooling, 1=LossAdaptive)")
        ->capture_default_str()->group(schedule);
    app.add_option("--speed", eo.learningRate, "Initial learning rate (both schedules)")
        ->capture_default_str()->group(schedule);
    app.add_option("--warmup-steps", eo.warmupSteps,
                   "Linear learning rate ramp-up over the first steps (both schedules)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-cooling", eo.lrCoolingFactor,
                   "Per-step multiplicative learning rate decay (schedule 0 only)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-decay-factor", eo.lrDecayFactor,
                   "Multiplicative learning rate drop on a decay event (schedule 1 only)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-decay-threshold", eo.lrDecayThreshold,
                   "Decay when rate(t) stays below this loss-decrease rate (schedule 1 only)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-adapt-patience", eo.lrAdaptPatience,
                   "Consecutive in-zone steps before a decay OR growth event (schedule 1 only)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-growth-factor", eo.lrGrowthFactor,
                   "Multiplicative learning rate growth while the loss keeps decreasing fast "
                   "(schedule 1 only; 1.0 disables growth)")
        ->capture_default_str()->group(schedule);
    app.add_option("--lr-growth-threshold", eo.lrGrowthThreshold,
                   "Grow when rate(t) stays above this loss-decrease rate (schedule 1 only)")
        ->capture_default_str()->group(schedule);

    const std::string stopping = "Stopping criterion";
    app.add_option("--stop-criterion", eo.stopCriterion,
                   "Signal that terminates the run (0=Displacement, 1=Loss)")
        ->capture_default_str()->group(stopping);
    app.add_option("--stop-displacement-tol", eo.stopDisplacementTol,
                   "Relative per-step node movement (mean displacement / radius of gyration) below which "
                   "the layout counts as settled (criterion 0)")
        ->capture_default_str()->group(stopping);
    app.add_option("--stop-displacement-patience", eo.stopDisplacementPatience,
                   "Settled steps in a row before stopping (criterion 0)")
        ->capture_default_str()->group(stopping);
    app.add_option("--stop-loss-tol", eo.stopLossTol,
                   "Converged once the relative loss decrease over a 30-step window stays below this (criterion 1)")
        ->capture_default_str()->group(stopping);
    app.add_option("--stop-loss-patience", eo.stopLossPatience,
                   "Sub-tolerance steps in a row before stopping (criterion 1)")
        ->capture_default_str()->group(stopping);
}
