# Build (x64 Native Tools Command Prompt for VS 2026, VCPKG_ROOT set):
#   cmake --preset default
#   cmake --build build
cmake_minimum_required(VERSION 3.28)
project(wind_tunnel LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
# GPU code for each generation: 75 = RTX 20 / GTX 16, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50 (the
# laptop this was developed on). The program picks the one for its GPU; one number alone builds faster.
set(CMAKE_CUDA_ARCHITECTURES 75 86 89 120)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_path(CGLTF_INCLUDE_DIR "cgltf.h" REQUIRED)
find_path(STB_INCLUDE_DIR "stb_image.h" REQUIRED)

add_executable(wind_tunnel
  src/main.cpp
  src/cpu_slab.cpp
  src/mesh.cpp
  src/moving_parts.cpp
  src/renderer.cpp
  src/voxelize.cpp
  src/voxelize.cu
  src/lbm.cu
  src/viz.cu
)
target_include_directories(wind_tunnel PRIVATE src ${CGLTF_INCLUDE_DIR} ${STB_INCLUDE_DIR})
target_compile_definitions(wind_tunnel PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_link_libraries(wind_tunnel PRIVATE
  CUDA::cudart
  OpenMP::OpenMP_CXX
  glad::glad
  glfw
  imgui::imgui
  glm::glm
  OpenGL::GL
  delayimp
)
# Load the OpenMP runtime at its first use: it reads OMP_WAIT_POLICY, which main() sets, while loading.
target_link_options(wind_tunnel PRIVATE /DELAYLOAD:vcomp140.dll)
target_compile_options(wind_tunnel PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo --expt-relaxed-constexpr -Xcompiler=/Zc:preprocessor>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /utf-8 /W3>
)
# The CPU slab's step runs 8 cells per instruction: AVX2 + FMA + F16C (any x86 CPU since 2013).
set_source_files_properties(src/cpu_slab.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
