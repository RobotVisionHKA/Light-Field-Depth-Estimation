// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Host-only runtime-tunable settings, mirrored from the CPU reference
// (LfDepthEstimation/src/Settings.h). These are mutable globals; kernels must
// receive the values they need by value (device code cannot read host globals).
//
// `RunningStatistics runStats` from the CPU is intentionally NOT mirrored yet — it
// is host-side instrumentation pulled in only when a phase that records statistics
// is ported. Add it (and RunningStatistics.h) at that point.
//

extern bool enablePrintDebugInfo;
extern bool enablePlotDebugWindows;

extern float depthSmoothingFactor; // scales REG_DIST_VAR (see SettingsConstants.h)
extern bool doSubPixelStereo;
extern bool alowOnlySubPixelAccuracy;

extern bool doRawImageFiltering;
extern bool doCpImageFiltering;

extern float varMin;
extern float varMax;

extern float varMaxPhoto;
extern float varMinPhoto;

extern float varMaxMatch;
extern float varMinMatch;

extern float varMaxSample;
extern float varMinSample;
