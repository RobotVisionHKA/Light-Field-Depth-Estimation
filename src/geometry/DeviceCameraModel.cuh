// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef DEVICE_CAMERA_MODEL_CUH
#define DEVICE_CAMERA_MODEL_CUH

//
// POD view of the version-3.0 camera model for kernels (passed by value). Built on the host
// from PlenopticModel30 plus the two pipeline settings that only exist with a model:
// use_central_perspective_projection and position_projection_plane.
//
// The double members stay double on purpose: the CPU evaluates every expression that
// touches bL0, B, the principal point, the pixel size and the distortion coefficients in
// double (they are double members of PlenopticModel) and narrows only on assignment to a
// float. Doing the same on the device keeps the projected coordinates -- and therefore the
// integer cell a pixel lands in -- identical.
//

struct CameraModelDeviceData {
    bool enabled = false;  ///< false = no camera model (the original no-model pipeline)

    bool useProj = false;       ///< use_central_perspective_projection
    float posProjPlane = 2.0f;  ///< position_projection_plane (in units of B)

    double principalPointX = 0, principalPointY = 0;  ///< pixel, on the model raster
    double pixelSize_mm = 0;
    double bL0_mm = 0;
    double B_mm = 0;
    double radialDist_mm[3] = {0, 0, 0};
    double tangentDist_mm[2] = {0, 0};
    bool mlCenterAdjustment = false;

    int scaleCpToRaw = 1;          ///< raw pixels per model pixel
    int imSizeX = 0, imSizeY = 0;  ///< model raster size
};

#endif  // DEVICE_CAMERA_MODEL_CUH
