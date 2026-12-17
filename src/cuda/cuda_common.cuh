// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#ifndef CUDA_COMMON_CUH
#define CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

// Macro to wrap CUDA function calls for error checking
#define gpuErrchk(ans) { cudaCommon::gpuAssert((ans), __FILE__, __LINE__); }

namespace cudaCommon {

    /**
     * @brief Handles CUDA errors by printing an error message and optionally exiting the program.
     *
     * This function checks the CUDA error code and if it indicates an error, it prints an error message
     * to `stderr` containing the error string, the file, and the line number where the error occurred.
     * Optionally, the program can be terminated if the `abort` flag is set to true.
     *
     * @param code The CUDA error code to check.
     * @param file The name of the source file where the error occurred.
     * @param line The line number in the source file where the error occurred.
     * @param abort A flag indicating whether to throw upon encountering an error. Default is true.
     *
     * @note This function should be used after CUDA function calls to check for errors.
     * @see gpuErrchk for macro usage that wraps CUDA function calls with error checking.
     */
    inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
    {
        if (code != cudaSuccess)
        {
            fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
            // Throw (rather than the old exit()) so a CUDA failure is CATCHABLE — a library must
            // not kill the host process. A consumer (e.g. the RVF depth module) catches this and
            // stops just the failing pipeline while the rest of the application keeps running.
            // A standalone driver that does not catch it still aborts, with the message above.
            // Pass abort=false for the rare print-and-continue case.
            if (abort)
                throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(code) +
                                         " (" + file + ":" + std::to_string(line) + ")");
        }
    }

}

#endif // CUDA_COMMON_CUH
