#pragma once
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Abort with file/line if a CUDA runtime call fails.
#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err_ = (call);                                                            \
        if (err_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(err_),     \
                         __FILE__, __LINE__);                                                 \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)
