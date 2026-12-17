// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
//
// Pure-compute benchmark for the CUDA depth-estimation pipeline.
//
// Pre-loads a set of images into host RAM, then runs the full pipeline
// (upload → gradient → estimate) in a tight loop with no disk I/O.
// Reports per-stage GPU timings and sustained throughput.
//
// Usage:
//   CudaDepthEstimation_bench <settings.yaml> [--frames N] [--warmup W] [--reps R] [--slots K]
//
//   settings.yaml   Same YAML schema as the main driver (needs input.* and settings.*).
//   --frames N      Pre-load the first N images (default: all, max 50).
//   --warmup W      Discard first W iterations for GPU warm-up (default: 5).
//   --reps R        Measure over R total iterations cycling through frames (default: 50).
//   --slots K       K frame-slot pipeline depth (default: 3). K=1 = serial baseline.
//
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "core/LfDepthEstimation.h"
#include "utils/Timing.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static void usage(const char* prog) {
    printf("Usage: %s <settings.yaml> [--frames N] [--warmup W] [--reps R] [--slots K]\n", prog);
}

int main(int argc, char** argv) {
    printf("================================================================================\n");
    printf("   CudaDepthEstimation — Pure-Compute Benchmark (no disk I/O)\n");
    printf("================================================================================\n");

    if (argc < 2) { usage(argv[0]); return 1; }

    // --- parse CLI ---
    int maxFrames = 50, warmup = 5, reps = 50, numSlots = 3;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--frames" && i+1 < argc) maxFrames = std::atoi(argv[++i]);
        else if (a == "--warmup" && i+1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--reps"   && i+1 < argc) reps   = std::atoi(argv[++i]);
        else if (a == "--slots"  && i+1 < argc) numSlots = std::atoi(argv[++i]);
        else { printf("Unknown flag: %s\n", a.c_str()); usage(argv[0]); return 1; }
    }
    if (numSlots < 1) numSlots = 1;

    // --- load YAML ---
    YAML::Node config = YAML::LoadFile(argv[1]);
    const std::string calibXml  = config["input"]["micro_lens_calibration_file_path"].as<std::string>();
    const std::string imagePath = config["input"]["raw_processed_images_path"].as<std::string>();
    const bool smoothAfterFilling = config["settings"] && config["settings"]["smooth_depth_map_after_filling"]
                                    ? config["settings"]["smooth_depth_map_after_filling"].as<bool>() : false;
    std::string fillMethodStr = "pushpull";
    if (config["settings"] && config["settings"]["fill_method"])
        fillMethodStr = config["settings"]["fill_method"].as<std::string>();
    if (const char* e = std::getenv("CDE_FILL_METHOD")) fillMethodStr = e;
    int fillRadius = 35;
    if (config["settings"] && config["settings"]["fill_depth_radius"])
        fillRadius = config["settings"]["fill_depth_radius"].as<int>();
    if (const char* e = std::getenv("CDE_FILL_RADIUS")) fillRadius = std::atoi(e);
    FillMethod fillMethod = FillMethod::PushPull;
    if (fillMethodStr == "radius") fillMethod = FillMethod::Radius;
    else if (fillMethodStr == "none") fillMethod = FillMethod::None;
    float resDiv = 2.0f;  // DEPTH_IM_RES_DIV default (CPU reference)
    if (config["settings"] && config["settings"]["depth_image_resolution_divider"])
        resDiv = config["settings"]["depth_image_resolution_divider"].as<float>();
    if (const char* e = std::getenv("CDE_RES_DIV")) resDiv = static_cast<float>(std::atof(e));
    if (resDiv < 1.0f) resDiv = 1.0f;
    int fillIterations = 1;
    if (config["settings"] && config["settings"]["fill_depth_iterations"])
        fillIterations = config["settings"]["fill_depth_iterations"].as<int>();
    if (const char* e = std::getenv("CDE_FILL_ITERATIONS")) fillIterations = std::atoi(e);
    float outlierFac = 4.0f;  // CPU reference (OUTLIER_REMOVAL_FAC)
    if (config["settings"] && config["settings"]["outlier_removal_factor"])
        outlierFac = config["settings"]["outlier_removal_factor"].as<float>();
    if (const char* e = std::getenv("CDE_OUTLIER_FAC")) outlierFac = static_cast<float>(std::atof(e));
    float outlierVarFac = 4.0f;  // CPU reference (OUTLIER_VARIANCE_REMOVAL_FAC)
    if (config["settings"] && config["settings"]["outlier_variance_removal_factor"])
        outlierVarFac = config["settings"]["outlier_variance_removal_factor"].as<float>();
    if (const char* e = std::getenv("CDE_OUTLIER_VAR_FAC"))
        outlierVarFac = static_cast<float>(std::atof(e));
    int smoothRadius = 5;  // CPU reference (11x11)
    if (config["settings"] && config["settings"]["smooth_filter_radius"])
        smoothRadius = config["settings"]["smooth_filter_radius"].as<int>();
    if (const char* e = std::getenv("CDE_SMOOTH_RADIUS")) smoothRadius = std::atoi(e);

    // --- collect image files ---
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(imagePath)) {
        if (!e.is_regular_file()) continue;
        const std::string n = e.path().filename().string();
        const std::string ext = e.path().extension().string();
        if (ext == ".bmp" || ext == ".png" || ext == ".jpg") names.push_back(e.path().string());
    }
    std::sort(names.begin(), names.end());
    if ((int)names.size() > maxFrames) names.resize(maxFrames);
    if (names.empty()) { printf("No images found in %s\n", imagePath.c_str()); return 1; }

    // --- pre-load all images into RAM ---
    printf("Pre-loading %zu images into host RAM...\n", names.size());
    cv::Mat first = cv::imread(names[0]);
    if (first.empty()) { printf("Cannot read first image.\n"); return 1; }
    const int width = first.cols, height = first.rows;
    printf("  Dimensions: %d x %d\n", width, height);

    std::vector<cv::Mat> frames(names.size());
    for (std::size_t i = 0; i < names.size(); ++i) {
        cv::Mat raw = cv::imread(names[i]);
        cv::cvtColor(raw, frames[i], cv::COLOR_RGB2GRAY);
    }
    printf("  Loaded %zu frames (%zu MB host RAM)\n", frames.size(),
           frames.size() * (std::size_t)width * height / (1024*1024));

    // --- build K orchestrator slots ---
    printf("\nBuilding %d pipeline slot%s  fill=%s%s  smooth=%s\n",
           numSlots, numSlots>1?"s":"",
           fillMethodStr.c_str(),
           fillMethod == FillMethod::Radius ? (" r=" + std::to_string(fillRadius)).c_str() : "",
           smoothAfterFilling ? "on" : "off");

    StageTimer T;
    std::vector<std::unique_ptr<LfDepthEstimation>> slots;
    slots.reserve(numSlots);
    for (int s = 0; s < numSlots; ++s) {
        auto e = std::make_unique<LfDepthEstimation>(width, height);
        e->setResolutionDivider(resDiv);  // before setGeometry: sizes the CP/TF buffers
        if (!e->setGeometry(calibXml)) { printf("Geometry failed.\n"); return 1; }
        e->setFillMethod(fillMethod);
        e->setFillRadius(fillRadius);
        e->setFillIterations(fillIterations);
        e->setOutlierRemovalFactor(outlierFac);
        e->setOutlierVarianceRemovalFactor(outlierVarFac);
        e->setSmoothRadius(smoothRadius);
        e->setTimer(&T);
        slots.push_back(std::move(e));
    }
    printf("Calibration loaded. Output: %d x %d\n", slots[0]->widthOut(), slots[0]->heightOut());

    // --- warm up (not timed, discards first W frames to let GPU reach steady state) ---
    printf("\nWarming up (%d iterations)...\n", warmup);
    for (int i = 0; i < warmup; ++i) {
        auto& est = *slots[i % numSlots];
        est.loadImage(frames[i % frames.size()]);
        est.computeGradient();
        est.estimate(smoothAfterFilling);
    }
    cudaDeviceSynchronize();

    // --- reset timer (warmup results discarded) — reconstruct in-place ---
    T.~StageTimer();
    new (&T) StageTimer{};
    for (int s = 0; s < numSlots; ++s) slots[s]->setTimer(&T);

    // --- benchmark loop ---
    printf("Benchmarking (%d iterations, %d slots)...\n\n", reps, numSlots);
    const auto t0 = Clock::now();
    int measured = 0;
    for (int i = 0; i < reps; ++i) {
        auto& est = *slots[i % numSlots];
        est.loadImage(frames[i % frames.size()]);
        est.computeGradient();
        if (!est.estimate(smoothAfterFilling)) continue;
        ++measured;
    }
    cudaDeviceSynchronize();  // flush last slot before stopping clock
    const double wallMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    // --- report ---
    T.report("Per-stage GPU timing over benchmark iterations (ms)");

    const double fps = 1000.0 * measured / wallMs;
    const double msPerFrame = wallMs / measured;
    printf("\n");
    printf("  Images measured : %d\n", measured);
    printf("  Total wall time : %.1f ms\n", wallMs);
    printf("  Per image (wall): %.2f ms\n", msPerFrame);
    printf("  Throughput      : %.2f img/s  (%.1f FPS)\n", fps, fps);
    printf("\n");
    if (fps >= 10.0)
        printf("  [PASS] >= 10 FPS target met (%.1f FPS)\n", fps);
    else
        printf("  [    ] < 10 FPS (%.1f FPS) — target not yet met\n", fps);
    printf("================================================================================\n");

    return fps >= 10.0 ? 0 : 1;
}
