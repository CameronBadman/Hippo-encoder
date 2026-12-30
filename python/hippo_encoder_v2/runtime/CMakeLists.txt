cmake_minimum_required(VERSION 3.24)
project(hippo_varloop LANGUAGES C CXX)
include(FetchContent)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_TOOLS OFF)
set(LLAMA_BUILD_SERVER OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(BUILD_SHARED_LIBS OFF)
FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/4ce0974e706b419540b3b3e94d08210963761654
    URL_HASH SHA256=5d51aec8e082784ea7c15c9297f3e4201c179ceefd35759e6476f9c55c39c267
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(llama_cpp)
add_executable(hippo-varloop capture.cpp)
target_link_libraries(hippo-varloop PRIVATE llama ggml)
target_compile_features(hippo-varloop PRIVATE cxx_std_17)

# Separate, CPU-only first-batch preprocessing. Never linked into the capture process.
add_executable(hippo-host-vocab EXCLUDE_FROM_ALL host_vocab.cpp)
target_link_libraries(hippo-host-vocab PRIVATE llama ggml)
target_compile_features(hippo-host-vocab PRIVATE cxx_std_17)
