#pragma once

#include <map>
#include <string>

enum class OptimizerType { Simple = 0, Adam = 1 };

enum class WeightType { Unit = 0, Degree = 1 };

// Sprk needs Rust at build time (WEMBED_USE_SPRK) and supports 2 to 16 dimensions.
// The slower KdTree always works, but has to be selected explicitly.
enum class IndexType { KdTree = 0, Sprk = 1 };

enum class InitialEmbType {RandomInitialEmbedder = 0, UniformInitialEmbedder = 1, LayeredInitialEmbedder = 2, BarycentricInitialEmbedder = 3, SGDInitialEmbedder = 4};

enum class LRScheduleType { ExponentialCooling = 0, LossAdaptive = 1 };

enum class StopCriterionType { Displacement = 0, Loss = 1 };

inline std::map<OptimizerType, std::string> optimizerTypeMap = {{OptimizerType::Simple, "Simple"},
                                                                {OptimizerType::Adam, "Adam"}};

inline std::map<InitialEmbType, std::string> initialEmbTypeName = {
    {InitialEmbType::RandomInitialEmbedder, "Random Embedder"},
    {InitialEmbType::UniformInitialEmbedder, "Uniform Embedder"},
    {InitialEmbType::LayeredInitialEmbedder, "Layered Embedder"},
    {InitialEmbType::BarycentricInitialEmbedder, "Barycentric Embedder"},
    {InitialEmbType::SGDInitialEmbedder, "Stochastic Gradient Descent Embedder"}
};

inline std::map<LRScheduleType, std::string> lrScheduleTypeMap = {
    {LRScheduleType::ExponentialCooling, "ExponentialCooling"}, {LRScheduleType::LossAdaptive, "LossAdaptive"}};

inline std::map<StopCriterionType, std::string> stopCriterionTypeMap = {
    {StopCriterionType::Displacement, "Displacement"},
    {StopCriterionType::Loss, "Loss"}};

inline std::map<WeightType, std::string> weightTypeMap = {
    {WeightType::Unit, "Unit"}, {WeightType::Degree, "Degree"}};

inline std::map<IndexType, std::string> indexTypeMap = {{IndexType::KdTree, "KdTree"}, {IndexType::Sprk, "Sprk"}};

struct EmbedderOptions {
    int embeddingDimension = 4;
    double dimensionHint = -1.0;  // hint for the dimension of the input graph

    // Force parameters
    WeightType weightType = WeightType::Degree;  // determines how the weights are initially set
    IndexType indexType = IndexType::Sprk;  // determines the type of index used for the embedding
    InitialEmbType initEmbType = InitialEmbType::RandomInitialEmbedder;
    size_t anchorNodes = 0;
    double doublingFactor = 4.0;  // growth of the weight-class bounds; 4 was briefly benchmarked
    double dynamicQueryBuffer = -1.0;  // rembed DynamicQuery: 3/d was briefly benchmarked
    double dynamicQueryMinReuses = 2.0;  // internal: steps a fresh buffer must be expected to survive to be worth
                                         // filling; swept 1..8 with no measurable effect
    double centreScale = 0.0; //factor by which each node is drawn to the centre
    double expansionStretch = 1.0;  // relative amount by which the embeddings is stretched during layer expansion

    // Gradient descent parameters
    OptimizerType optimizerType = OptimizerType::Adam;
    int maxIterations = 10000;
    double simpleOptMaxDisplacement = 1.0;  // per-step displacement cap (SimpleOptimizer only)

    // Learning rate schedule parameters (lr* prefix). Every parameter states which schedules read it.
    LRScheduleType lrScheduleType = LRScheduleType::ExponentialCooling;
    double learningRate = 10;       // initial learning rate (both schedules)
    int warmupSteps = 20;           // linear LR ramp-up over the first steps (both schedules)
    double lrCoolingFactor = 0.995;  // per-step multiplicative decay (ExponentialCooling only);
                                    // strong influence on runtime but increases quality
    double lrDecayFactor = 0.5;     // multiplicative drop on a decay event (LossAdaptive only)
    double lrDecayThreshold = 1e-2;  // decay when the loss-decrease rate stays below this (LossAdaptive only)
    int lrAdaptPatience = 20;       // consecutive in-zone steps before a decay OR growth event (LossAdaptive only)
    double lrGrowthFactor = 1.0;    // multiplicative growth while the loss keeps decreasing fast
                                    // (LossAdaptive only; 1.0 disables growth -> pure plateau decay)
    double lrGrowthThreshold = 1e-1;  // grow when the loss-decrease rate stays above this (LossAdaptive only)

    // Stopping criterion (maxIterations always applies as a hard cap).
    StopCriterionType stopCriterion = StopCriterionType::Loss;  // which signal terminates the run

    // Displacement stopping criterion (StopCriterionType::Displacement).
    double stopDisplacementTol = 3e-4;  // relative per-step node movement (mean displacement / radius of
                                        // gyration) below which the layout counts as settled
    int stopDisplacementPatience = 5;   // settled steps in a row before stopping

    // Shared loss-progress signal (loss* prefix): windowed relative loss decrease rate(t),
    // consumed by both the loss stop criterion and the LossAdaptive schedule. Internal:
    // window and smoothing were swept (W in 10..100, smoothing in 0.15..1) without effect
    // at matched per-step tolerance, so they are not part of the public interface.
    double lossSmoothingFactor = 0.3;  // EMA weight of the newest loss sample before the monitor sees it
                                       // (1.0 disables smoothing); a light denoise on rate(t)
    int lossRateWindow = 30;           // steps over which the relative loss-decrease rate is measured
                                       // (a real window; per-step change is too noisy to threshold)
    double lossFloor = 1e-5;           // per node; rate(t) denominator is floored at lossFloor * n so that
                                       // a loss near 0 (perfectly embeddable graph) is stagnation, not noise

    // Loss stagnation stopping criterion (StopCriterionType::Loss).
    double stopLossTol = 1e-3;   // ftol: converged once rate(t) stays below this (relative decrease over the window)
    int stopLossPatience = 50;   // sub-tolerance steps in a row before stopping.
                                 // Recommended ordering: lrGrowthThreshold > lrDecayThreshold >= stopLossTol,
                                 // and lrAdaptPatience < stopLossPatience so LossAdaptive cools a few times first.
};
