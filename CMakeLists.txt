cmake_minimum_required(VERSION 3.18)
project(trt_det_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# 75 = Turing (Colab T4). Override with -DCMAKE_CUDA_ARCHITECTURES=89 for L4 / RTX 4090.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)

# TensorRT: apt packages put headers in /usr/include/x86_64-linux-gnu.
# For a tarball install, pass -DTENSORRT_ROOT=/path/to/TensorRT-10.x
set(TENSORRT_ROOT "" CACHE PATH "TensorRT install root (optional)")
find_path(TRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT}/include /usr/include/x86_64-linux-gnu)
find_library(TRT_NVINFER nvinfer HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu)
find_library(TRT_ONNXPARSER nvonnxparser HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu)
if(NOT TRT_INCLUDE_DIR OR NOT TRT_NVINFER OR NOT TRT_ONNXPARSER)
  message(FATAL_ERROR "TensorRT not found. Run scripts/setup_colab.sh or set TENSORRT_ROOT.")
endif()
message(STATUS "TensorRT include: ${TRT_INCLUDE_DIR}")

# Engine builder: ONNX -> .engine
add_executable(build_engine src/build_engine.cpp)
target_include_directories(build_engine PRIVATE ${TRT_INCLUDE_DIR})
target_link_libraries(build_engine PRIVATE ${TRT_NVINFER} ${TRT_ONNXPARSER} CUDA::cudart)

# The pipeline
add_executable(det_pipeline
  src/main.cpp
  src/trt_detector.cpp
  src/preprocess.cu
  src/postprocess.cpp)
target_include_directories(det_pipeline PRIVATE ${TRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(det_pipeline PRIVATE ${TRT_NVINFER} ${OpenCV_LIBS} CUDA::cudart)

# Stage 2: pipelined version (threads + queues + one CUDA stream per slot)
find_package(Threads REQUIRED)
add_executable(det_pipeline_mt
  src/main_pipelined.cpp
  src/trt_detector.cpp
  src/preprocess.cu
  src/postprocess.cpp)
target_include_directories(det_pipeline_mt PRIVATE ${TRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(det_pipeline_mt PRIVATE ${TRT_NVINFER} ${OpenCV_LIBS} CUDA::cudart Threads::Threads)

# CPU-only unit tests (no GPU needed)
add_executable(test_queue tests/test_queue.cpp)
target_include_directories(test_queue PRIVATE src)
target_link_libraries(test_queue PRIVATE Threads::Threads)

# CPU-only unit test for postprocess (no GPU needed)
add_executable(test_postprocess tests/test_postprocess.cpp src/postprocess.cpp)
target_include_directories(test_postprocess PRIVATE src)
