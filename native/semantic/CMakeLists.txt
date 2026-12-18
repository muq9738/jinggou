cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(uav_semantic_native LANGUAGES C CXX)
  include(CTest)
endif()

find_package(Threads REQUIRED)
find_package(ZLIB QUIET)

set(UAVSEM_SOURCES
  npy_npz_io.cpp
  morton_spatial.cpp
  backproject_crf.cpp
  backend_cpu_simd.cpp
  instances_hierarchy.cpp
  gaussian_semantics.cpp
  exporter_3dtiles.cpp
  overrides_stream.cpp
  inference_2d_ort.cpp
)

if(APPLE)
  enable_language(OBJCXX)
  list(APPEND UAVSEM_SOURCES
    apple/backend_apple_metal.mm
    apple/inference_2d_mpsgraph.mm
  )
elseif(WIN32)
  list(APPEND UAVSEM_SOURCES windows/backend_win_cuda_loader.cpp)
else()
  list(APPEND UAVSEM_SOURCES image_decode_fallback.cpp)
endif()

add_library(uav_semantic_core STATIC ${UAVSEM_SOURCES})
target_compile_features(uav_semantic_core PUBLIC cxx_std_20)
set_target_properties(uav_semantic_core PROPERTIES CXX_EXTENSIONS OFF)

target_include_directories(uav_semantic_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../src"
  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party"
)

# Optional ONNX Runtime C API headers (runtime loaded dynamically via dlopen/LoadLibraryW)
find_path(UAVSEM_ORT_INCLUDE_DIR
  NAMES onnxruntime_c_api.h
  HINTS
    "$ENV{ONNXRUNTIME_ROOT}/include"
    "$ENV{ONNXRUNTIME_ROOT}/include/onnxruntime"
    "/opt/homebrew/opt/onnxruntime/include/onnxruntime"
    "/usr/local/opt/onnxruntime/include/onnxruntime"
    "/usr/include/onnxruntime"
    "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime"
)
if(UAVSEM_ORT_INCLUDE_DIR)
  target_include_directories(uav_semantic_core PRIVATE "${UAVSEM_ORT_INCLUDE_DIR}")
  target_compile_definitions(uav_semantic_core PRIVATE UAVSEM_HAS_ORT_HEADERS=1)
endif()

target_link_libraries(uav_semantic_core PUBLIC Threads::Threads)
if(ZLIB_FOUND)
  target_link_libraries(uav_semantic_core PUBLIC ZLIB::ZLIB)
else()
  target_compile_definitions(uav_semantic_core PUBLIC UAVSEM_NO_ZLIB=1)
endif()

if(APPLE)
  set_source_files_properties(
    apple/backend_apple_metal.mm
    apple/inference_2d_mpsgraph.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc"
  )
  target_link_libraries(uav_semantic_core PUBLIC
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework MetalPerformanceShadersGraph"
    "-framework ImageIO"
    "-framework CoreGraphics"
  )
elseif(WIN32)
  target_compile_definitions(uav_semantic_core PUBLIC NOMINMAX)
  target_link_libraries(uav_semantic_core PUBLIC psapi ole32 windowscodecs uuid shell32)
else()
  target_link_libraries(uav_semantic_core PUBLIC ${CMAKE_DL_LIBS})
endif()

if(MSVC)
  target_compile_options(uav_semantic_core PRIVATE /W4 /utf-8 /bigobj)
else()
  target_compile_options(uav_semantic_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(jinggou-semantic main_cli.cpp)
target_link_libraries(jinggou-semantic PRIVATE uav_semantic_core)
if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/utf8.manifest")
  target_sources(jinggou-semantic PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/utf8.manifest")
endif()

# Optional NVIDIA CUDA plugin DLL on Windows / Linux when CUDA Toolkit is present
option(UAVSEM_BUILD_CUDA_PLUGIN "Build NVIDIA CUDA accelerator plugin (uav_semantic_cuda)" OFF)
if(UAVSEM_BUILD_CUDA_PLUGIN)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_library(uav_semantic_cuda SHARED cuda/backend_win_cuda.cu)
    set_target_properties(uav_semantic_cuda PROPERTIES
      CUDA_STANDARD 17
      CUDA_ARCHITECTURES "75;86;89;90"
      PREFIX ""
    )
    target_include_directories(uav_semantic_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    install(TARGETS uav_semantic_cuda RUNTIME DESTINATION bin LIBRARY DESTINATION bin)
  else()
    message(WARNING "UAVSEM_BUILD_CUDA_PLUGIN=ON but no CUDA compiler found; skipping uav_semantic_cuda")
  endif()
endif()

if(BUILD_TESTING)
  add_executable(uav-semantic-tests tests/semantic_engine_cases.cpp)
  target_link_libraries(uav-semantic-tests PRIVATE uav_semantic_core)
  add_test(NAME native-semantic-engine COMMAND uav-semantic-tests)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/semantic_metadata_cases.cpp")
    add_executable(uav-semantic-metadata-tests ../tests/semantic_metadata_cases.cpp)
    target_compile_features(uav-semantic-metadata-tests PRIVATE cxx_std_20)
    target_include_directories(uav-semantic-metadata-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src" "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")
    add_test(NAME native-semantic-metadata COMMAND uav-semantic-metadata-tests)
  endif()
endif()

install(TARGETS jinggou-semantic RUNTIME DESTINATION bin)
