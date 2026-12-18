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
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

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

find_package(Threads REQUIRED)

# Shared code, compiled once and linked into every GPU tool.
add_library(pipeline_core STATIC
  src/trt_detector.cpp
  src/preprocess.cu
  src/postprocess.cpp
  src/gpu_postprocess.cu
  src/int8_calibrator.cpp
  src/kalman_filter.cpp
  src/byte_tracker.cpp)
target_include_directories(pipeline_core PUBLIC src ${TRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pipeline_core PUBLIC ${TRT_NVINFER} ${OpenCV_LIBS} CUDA::cudart Threads::Threads)
# Stage 4b: NVDEC decoding through FFmpeg's libraries (optional).
# Without the FFmpeg dev packages everything still builds; --nvdec then reports
# that it is unavailable.
find_package(PkgConfig)
if(PkgConfig_FOUND)
  pkg_check_modules(LIBAV IMPORTED_TARGET libavformat libavcodec libavutil)
endif()
if(LIBAV_FOUND)
  message(STATUS "FFmpeg libraries found: NVDEC support enabled")
  target_sources(pipeline_core PRIVATE src/nvdec_reader.cpp)
  # CUDA driver API (cuCtxGetCurrent) to hand our CUDA context to FFmpeg.
  target_link_libraries(pipeline_core PUBLIC PkgConfig::LIBAV CUDA::cuda_driver)
  target_compile_definitions(pipeline_core PUBLIC HAVE_NVDEC=1)
else()
  message(STATUS "FFmpeg dev libraries not found: building without NVDEC (--nvdec disabled)")
endif()

# The TensorRT 10 INT8 calibrator API is deprecated (removed in 11): silence the warnings.
target_compile_options(pipeline_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>)

# Engine builder: ONNX -> .engine (FP32 / FP16 / INT8 with calibration)
add_executable(build_engine src/build_engine.cpp)
target_link_libraries(build_engine PRIVATE pipeline_core ${TRT_ONNXPARSER})

# Stage 1: serial pipeline
add_executable(det_pipeline src/main.cpp)
target_link_libraries(det_pipeline PRIVATE pipeline_core)

# Stage 2: pipelined version (threads + queues + one CUDA stream per slot)
add_executable(det_pipeline_mt src/main_pipelined.cpp)
target_link_libraries(det_pipeline_mt PRIVATE pipeline_core)

# Stage 3: accuracy evaluation on COCO + engine inspection
add_executable(eval_coco src/eval_coco.cpp)
target_link_libraries(eval_coco PRIVATE pipeline_core)
add_executable(inspect_engine src/inspect_engine.cpp)
target_link_libraries(inspect_engine PRIVATE pipeline_core)

# Stage 4b: CPU decode vs NVDEC decode must give the same network input
# Stage 4d: many camera streams with batched inference (needs NVDEC)
if(LIBAV_FOUND)
  add_executable(compare_decode src/compare_decode.cpp)
  target_link_libraries(compare_decode PRIVATE pipeline_core)
  add_executable(det_multistream src/main_multistream.cpp)
  target_link_libraries(det_multistream PRIVATE pipeline_core)
endif()

# Stage 4a: GPU postprocess must match the CPU path (needs a GPU to run)
add_executable(test_gpu_postprocess tests/test_gpu_postprocess.cu)
target_link_libraries(test_gpu_postprocess PRIVATE pipeline_core)

# CPU-only unit tests (no GPU needed)
add_executable(test_tracker tests/test_tracker.cpp src/byte_tracker.cpp src/kalman_filter.cpp)
target_include_directories(test_tracker PRIVATE src)

add_executable(test_queue tests/test_queue.cpp)
target_include_directories(test_queue PRIVATE src)
target_link_libraries(test_queue PRIVATE Threads::Threads)

# CPU-only unit test for postprocess (no GPU needed)
add_executable(test_postprocess tests/test_postprocess.cpp src/postprocess.cpp)
target_include_directories(test_postprocess PRIVATE src)
