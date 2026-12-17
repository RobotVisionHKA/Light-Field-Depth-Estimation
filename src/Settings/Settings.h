// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// Aggregator for host translation units: pulls in both the device-safe compile-time
// constants and the host-only runtime-tunable variables. Mirrors the single
// CPU-side Settings.h (LfDepthEstimation/src/Settings.h).
//
// Device (.cu) code should include only "Settings/SettingsConstants.h" and receive
// runtime values as kernel parameters.
//
#include "SettingsConstants.h"
#include "SettingsRuntime.h"
