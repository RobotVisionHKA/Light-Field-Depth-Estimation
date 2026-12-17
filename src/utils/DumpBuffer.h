// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once
//
// DumpBuffer — a tiny, dependency-free binary container for dumping and loading
// raw numeric buffers. Used to capture CPU-reference intermediates (gradients, depth
// maps, ...) as golden data and to compare them against CUDA kernel output in tests.
//
// Header-only, pure C++17/STL: no CUDA, no OpenCV. Include from BOTH the CPU
// reference project and the CUDA test harness so the on-disk format stays in sync.
//
// File layout (little-endian host assumed; both sides are x86-64):
//   char[4]  magic   = "DMP1"
//   int32    width
//   int32    height
//   int32    channels
//   int32    elemSize     (sizeof element, e.g. 4 for float)
//   bytes[width*height*channels*elemSize]  raw payload, row-major
//
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dump {

struct Header {
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t channels = 1;
    std::int32_t elemSize = 0;

    std::size_t elementCount() const {
        return static_cast<std::size_t>(width) * height * channels;
    }
};

static constexpr char kMagic[4] = {'D', 'M', 'P', '1'};

/**
 * @brief Write `width*height*channels` elements of T to `path` in the DMP1 format.
 */
template <typename T>
inline void writeBuffer(const std::string& path, const T* data, std::int32_t width,
                        std::int32_t height, std::int32_t channels = 1) {
    static_assert(std::is_trivially_copyable<T>::value, "DumpBuffer requires trivially copyable T");
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("DumpBuffer: cannot open for writing: " + path);
    }
    const std::int32_t elemSize = static_cast<std::int32_t>(sizeof(T));
    f.write(kMagic, 4);
    f.write(reinterpret_cast<const char*>(&width), sizeof(width));
    f.write(reinterpret_cast<const char*>(&height), sizeof(height));
    f.write(reinterpret_cast<const char*>(&channels), sizeof(channels));
    f.write(reinterpret_cast<const char*>(&elemSize), sizeof(elemSize));
    const std::size_t n = static_cast<std::size_t>(width) * height * channels;
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
    if (!f) {
        throw std::runtime_error("DumpBuffer: write failed: " + path);
    }
}

template <typename T>
inline void writeBuffer(const std::string& path, const std::vector<T>& data, std::int32_t width,
                        std::int32_t height, std::int32_t channels = 1) {
    writeBuffer<T>(path, data.data(), width, height, channels);
}

/**
 * @brief Read a DMP1 buffer of element type T. Throws on missing file, bad magic, or
 *        an elemSize that does not match sizeof(T).
 */
template <typename T>
inline std::vector<T> readBuffer(const std::string& path, Header& headerOut) {
    static_assert(std::is_trivially_copyable<T>::value, "DumpBuffer requires trivially copyable T");
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("DumpBuffer: cannot open for reading: " + path);
    }
    char magic[4];
    f.read(magic, 4);
    for (int i = 0; i < 4; ++i) {
        if (magic[i] != kMagic[i]) {
            throw std::runtime_error("DumpBuffer: bad magic in " + path);
        }
    }
    f.read(reinterpret_cast<char*>(&headerOut.width), sizeof(headerOut.width));
    f.read(reinterpret_cast<char*>(&headerOut.height), sizeof(headerOut.height));
    f.read(reinterpret_cast<char*>(&headerOut.channels), sizeof(headerOut.channels));
    f.read(reinterpret_cast<char*>(&headerOut.elemSize), sizeof(headerOut.elemSize));
    if (headerOut.elemSize != static_cast<std::int32_t>(sizeof(T))) {
        throw std::runtime_error("DumpBuffer: elemSize mismatch in " + path);
    }
    std::vector<T> out(headerOut.elementCount());
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(out.size() * sizeof(T)));
    if (!f) {
        throw std::runtime_error("DumpBuffer: read failed (truncated?): " + path);
    }
    return out;
}

template <typename T>
inline std::vector<T> readBuffer(const std::string& path) {
    Header h;
    return readBuffer<T>(path, h);
}

}  // namespace dump
