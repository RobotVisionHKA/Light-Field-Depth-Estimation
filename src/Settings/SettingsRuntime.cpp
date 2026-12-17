// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "SettingsRuntime.h"
//
// Default values mirror the CPU reference (LfDepthEstimation/src/Settings.cpp).
//

bool enablePrintDebugInfo = true;
bool enablePlotDebugWindows = false;

bool doSubPixelStereo = true;
bool alowOnlySubPixelAccuracy = true;

bool doRawImageFiltering = true;
bool doCpImageFiltering = true;

float depthSmoothingFactor = 1;

float varMin = 100;
float varMax = -1;

float varMaxPhoto = 100;
float varMinPhoto = -1;

float varMaxMatch = 100;
float varMinMatch = -1;

float varMaxSample = 100;
float varMinSample = -1;
