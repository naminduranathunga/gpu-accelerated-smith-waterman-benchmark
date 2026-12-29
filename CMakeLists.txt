cmake_minimum_required(VERSION 3.18)
project(SW_GPU_Bench)

# Require CUDA
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

# Target Maxwell architecture (sm_50 / sm_52)
# We use sm_52 as a good baseline for Maxwell GPUs like GTX 970/980
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 50 52)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Define source files for the different runners
set(CORE_SOURCES src/main.cpp src/sw_kernel.cu src/metrics.cpp src/stream_buffer.cu)
set(RUNNER_SYNC src/runner_sync.cu)
set(RUNNER_DUAL src/runner_dual_buffer.cu)
set(RUNNER_TRIPLE src/runner_triple_buffer.cu)
set(RUNNER_CIRCULAR src/runner_circular.cu)
set(RUNNER_UNIFIED src/runner_unified.cu)

# Main executable
add_executable(sw_benchmark 
    ${CORE_SOURCES} 
    ${RUNNER_SYNC}
    ${RUNNER_DUAL}
    ${RUNNER_TRIPLE}
    ${RUNNER_CIRCULAR}
    ${RUNNER_UNIFIED}
)

target_link_libraries(sw_benchmark PRIVATE CUDA::cudart)
