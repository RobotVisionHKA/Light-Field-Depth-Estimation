// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "EpiPolarWeb.h"

#include <cmath>

#include "Settings/Settings.h"  // MAX_BASE_LINE

void EpiPolarWeb::build(float lensDiameter, double rotation, bool rotationOnGrid,
                        bool useModel_3_0) {
    rings.clear();

    // maximum baseline distance (in pixels)
    const float maxDist = lensDiameter * MAX_BASE_LINE;

    // epipolar lines to the next neighbouring micro lenses
    EpiPolarLine epl_0(1, 0, lensDiameter, 2.0f);
    EpiPolarLine epl_1(0.5, sqrt(0.75), lensDiameter, 2.0f);
    EpiPolarLine _epl_1(-0.5, -sqrt(0.75), lensDiameter, 2.0f);
    EpiPolarLine epl_2(0.5, -sqrt(0.75), lensDiameter, 2.0f);
    EpiPolarLine _epl_2(-0.5, sqrt(0.75), lensDiameter, 2.0f);

    if (rotationOnGrid) {
        const double cosAlpha = cos(rotation);
        const double sinAlpha = sin(rotation);
        double epx, epy;
        auto rot = [&](EpiPolarLine& e) {
            epx = e.epiLine[0];
            epy = e.epiLine[1];
            e.epiLine[0] = epx * cosAlpha + epy * sinAlpha;
            e.epiLine[1] = -epx * sinAlpha + epy * cosAlpha;
        };
        rot(epl_0);
        rot(epl_1);
        rot(_epl_1);
        rot(epl_2);
        rot(_epl_2);
    }

    int i = 0;
    std::vector<EpiPolarLine> epi_Lines;
    epi_Lines.push_back(epl_1);
    epi_Lines.push_back(epl_2);
    while (epi_Lines.back().baseLineDist < maxDist) {
        EpiPolarLine n1, n2;
        if (i % 2 == 0) {
            n1 = epi_Lines[i * 2].add(_epl_2);
            n2 = epi_Lines[i * 2 + 1].add(_epl_1);
        } else {
            n1 = epi_Lines[i * 2].add(epl_1);
            n2 = epi_Lines[i * 2 + 1].add(epl_2);
        }
        epi_Lines.push_back(n1);
        epi_Lines.push_back(n2);
        i++;
    }
    epi_Lines.push_back(epl_0);
    const int initLength = (int)epi_Lines.size();
    for (int j = 0; j < initLength; j++) {
        EpiPolarLine last = epi_Lines[j];
        while (last.baseLineDist < maxDist) {
            epi_Lines.push_back(last.add(epl_0));
            last = epi_Lines.back();
        }
    }

    // sort epipolar lines into rings by ascending baseline distance
    rings.push_back(std::vector<EpiPolarLine>());
    rings[0].push_back(epi_Lines[0]);

    bool isSmaller = false, isEqual = false;
    for (std::size_t k = 1; k < epi_Lines.size(); k++) {
        // lines pointing against the y-unit vector or out of range are ignored
        if ((epi_Lines[k].epiLine[1] == -1.0f) || (epi_Lines[k].baseLineDist > maxDist)) {
            continue;
        }
        isSmaller = false;
        isEqual = false;
        int ii;
        for (ii = 0; (ii < (int)rings.size()) && (!(isSmaller || isEqual)); ii++) {
            if (((float)rings[ii][0].baseLineDist) == ((float)epi_Lines[k].baseLineDist))
                isEqual = true;
            else if (rings[ii][0].baseLineDist > epi_Lines[k].baseLineDist)
                isSmaller = true;
        }

        if (isSmaller) {
            rings.insert(rings.begin() + ii - 1, std::vector<EpiPolarLine>());
            rings[ii - 1].push_back(epi_Lines[k]);
        } else if (isEqual) {
            rings[ii - 1].push_back(epi_Lines[k]);
        } else {
            rings.push_back(std::vector<EpiPolarLine>());
            rings.back().push_back(epi_Lines[k]);
        }
    }

    if (useModel_3_0) {
        // also append inverse epipolar lines per ring
        for (std::size_t r = 0; r < rings.size(); r++) {
            const std::size_t sizeBaseLineDist = rings[r].size();
            for (std::size_t ii = 0; ii < sizeBaseLineDist; ii++) {
                rings[r].emplace_back(-rings[r][ii].epiLine[0], -rings[r][ii].epiLine[1],
                                      rings[r][ii].baseLineDist, (float)rings[r][ii].minVirtualDepth);
            }
        }
    }

    flatten();
}

void EpiPolarWeb::flatten() {
    ringOffsets.clear();
    epx.clear();
    epy.clear();
    baseLineDist.clear();
    minVirtualDepth.clear();

    ringOffsets.push_back(0);
    for (const auto& ring : rings) {
        for (const auto& line : ring) {
            epx.push_back(line.epiLine[0]);
            epy.push_back(line.epiLine[1]);
            baseLineDist.push_back(line.baseLineDist);
            minVirtualDepth.push_back(line.minVirtualDepth);
        }
        ringOffsets.push_back((int)epx.size());
    }
}
