// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "opencv_wrapper.h"

#include <iostream>

opencv::opencv(std::string filePath_check) {
    if (fileManagement::parentDirExists(filePath_check)) {
        filePath = std::move(filePath_check);
    }
}

bool opencv::read(cv::ImreadModes imread_modes) {
    if (!fileManagement::fileExists(filePath)) {
        std::cerr << "Error: file does not exist: " << filePath << std::endl;
        return false;
    }

    image = cv::imread(filePath, imread_modes);

    if (image.empty()) {
        std::cerr << "Error: could not read the image: " << filePath << std::endl;
        return false;
    }

    return true;
}

void opencv::printDebug() const {
    if (image.empty()) {
        std::cerr << "Error: nothing to debug. Image is empty" << std::endl;
        return;
    }
    std::cout << "Image size: " << image.cols << " x " << image.rows << std::endl;
    std::cout << "Number of channels: " << image.channels() << std::endl;
}

const cv::Mat& opencv::getImage() const {
    if (image.empty()) {
        std::cerr << "Warning: Image is empty." << std::endl;
    }
    return image;
}
