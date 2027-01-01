# engine/src/dsv41/CMakeLists.txt - Cleanroom DeepSeek-V4.1-Flash-1214 engine (strata-dsv41)
# Standalone or parent-compatible (via -DSTRATA_BUILD_DSV41=ON in engine/CMakeLists.txt).
# 100% cleanroom: ZERO ggml, ZERO llama.cpp, ZERO MMQ, ZERO MITNC-1.0.

cmake_minimum_required(VERSION 3.24)

get_filename_component(_dsv41_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_dsv41_tests_dir "${_dsv41_engine_root}/tests/dsv41")

set(_dsv41_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_dsv41_standalone ON)
  set(_dsv41_version "0.1.90")
  if(EXISTS "${_dsv41_engine_root}/CMakeLists.txt")
    file(STRINGS "${_dsv41_engine_root}/CMakeLists.txt" _dsv41_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_dsv41_ver_lines)
      list(GET _dsv41_ver_lines 0 _dsv41_ver_line)
      if(_dsv41_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_dsv41_version "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
  project(strata-dsv41 VERSION ${_dsv41_version} LANGUAGES CXX)
  add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_ENABLE_HIP "Build AMD HIP strata-dsv41 binary and GPU tests" OFF)
  option(STRATA_ENABLE_CUDA "Build CUDA strata-dsv41 binary and GPU tests" ON)
  option(STRATA_BUILD_TESTS "Build strata-dsv41 unit tests" ON)
  if(STRATA_ENABLE_HIP)
    set(STRATA_ENABLE_CUDA OFF CACHE BOOL "Build CUDA strata-dsv41 binary and GPU tests" FORCE)
  endif()
  if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
    set(STRATA_CPU_X86 ON)
  else()
    set(STRATA_CPU_X86 OFF)
  endif()
  find_package(Threads REQUIRED)
  # Warn clearly if CUDA host compiler and C++ compiler differ (prevents mixed GCC 14/15 LTO & ABI mismatches).
  if(STRATA_ENABLE_CUDA AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
     AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15 AND DEFINED CMAKE_CUDA_HOST_COMPILER
     AND NOT CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
    message(WARNING "strata-dsv41: CMAKE_CXX_COMPILER (${CMAKE_CXX_COMPILER}) != CMAKE_CUDA_HOST_COMPILER (${CMAKE_CUDA_HOST_COMPILER}); pass -DCMAKE_CXX_COMPILER=${CMAKE_CUDA_HOST_COMPILER} to unify toolchains.")
  endif()
  if(STRATA_ENABLE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
      set(CMAKE_HIP_ARCHITECTURES "gfx1031;gfx1100;gfx1151;gfx1201" CACHE STRING "AMD HIP architectures (RDNA2/3/3.5/4)" FORCE)
    endif()
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(hip CONFIG REQUIRED)
    find_package(hipblas CONFIG REQUIRED)
    set(_dsv41_hip_blas_targets roc::hipblas)
    if(hipblas_VERSION VERSION_LESS "1.0")
      find_package(rocblas CONFIG REQUIRED)
      list(APPEND _dsv41_hip_blas_targets roc::rocblas)
    endif()
    if(WIN32 AND EXISTS "${_dsv41_engine_root}/cmake/strata-utf8.manifest")
      add_library(strata_dsv41_hip_win_manifest INTERFACE)
      target_link_options(strata_dsv41_hip_win_manifest INTERFACE
        "LINKER:/MANIFEST:EMBED"
        "LINKER:/MANIFESTINPUT:${_dsv41_engine_root}/cmake/strata-utf8.manifest")
      link_libraries(strata_dsv41_hip_win_manifest)
    endif()
  elseif(STRATA_ENABLE_CUDA)
    if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
      set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    endif()
    set(_dsv41_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_dsv41_cuda_arch_defaulted ON)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(_dsv41_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90;120a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
  endif()
endif()

# Ensure cleanroom strata_quant library exists (zero ggml dependency).
if(NOT TARGET strata_quant)
  set(_sq "${_dsv41_engine_root}")
  set(_dsv41_sq_srcs
    "${_sq}/src/quant/types.cpp"
    "${_sq}/src/quant/isa.cpp"
    "${_sq}/src/quant/dispatch.cpp"
    "${_sq}/src/quant/selfcheck.cpp"
    "${_sq}/src/quant/act_ref.cpp"
    "${_sq}/src/quant/dot_generic.cpp"
    "${_sq}/src/quant/dequant.cpp"
  )
  add_library(strata_quant STATIC ${_dsv41_sq_srcs})
  target_include_directories(strata_quant PUBLIC "${_sq}/include" PRIVATE "${_sq}/src/quant")
  if(NOT STRATA_CPU_X86)
    target_sources(strata_quant PRIVATE "${_sq}/src/quant/sk_codecs.cpp")
  endif()
  if(NOT MSVC)
    set_source_files_properties("${_sq}/src/quant/dot_generic.cpp" "${_sq}/src/quant/act_ref.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  if(STRATA_CPU_X86)
    target_sources(strata_quant PRIVATE
      "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
      "${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
      "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
      "${_sq}/src/quant/sk_dispatch.cpp" "${_sq}/src/quant/sk_codecs_base.cpp"
      "${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
    )
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
    if(MSVC)
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp" "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_sources(strata_quant PRIVATE "${_sq}/src/quant/arm/dot_neon.cpp" "${_sq}/src/quant/arm/act_neon.cpp")
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_ARM_TIERS=1)
    set_source_files_properties("${_sq}/src/quant/arm/dot_neon.cpp" "${_sq}/src/quant/arm/act_neon.cpp"
      PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
  endif()
endif()

# Per-ISA compile options for cleanroom Q1_0 CPU kernels (runtime CPUID dispatch in ds4_q10_cpu.cpp).
set(_dsv41_q10_cpu_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
)
if(STRATA_CPU_X86)
  if(MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

# Wave S16 host tuning, -fno-plt, and CUDA ptxas register/spill visibility options (portable defaults).
set(STRATA_DSV41_HOST_ARCH "" CACHE STRING "Optional x86_64 host -march/-mtune target for strata-dsv41 (e.g. cascadelake, native)")
option(STRATA_DSV41_NO_PLT "Enable -fno-plt on Linux GCC/Clang host calls in strata-dsv41" ON)
option(STRATA_DSV41_PTXAS_STATS "Pass -Xptxas -v,-warn-spills on CUDA builds of strata-dsv41" ON)

set(_dsv41_host_opt_cxx "")
set(_dsv41_host_opt_cuda_xcomp "")
if(UNIX AND NOT APPLE AND STRATA_CPU_X86 AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
  if(STRATA_DSV41_NO_PLT)
    list(APPEND _dsv41_host_opt_cxx "-fno-plt")
    list(APPEND _dsv41_host_opt_cuda_xcomp "-fno-plt")
  endif()
  if(STRATA_DSV41_HOST_ARCH)
    list(APPEND _dsv41_host_opt_cxx "-march=${STRATA_DSV41_HOST_ARCH}" "-mtune=${STRATA_DSV41_HOST_ARCH}" "-mprefer-vector-width=256")
    list(APPEND _dsv41_host_opt_cuda_xcomp "-march=${STRATA_DSV41_HOST_ARCH}" "-mtune=${STRATA_DSV41_HOST_ARCH}" "-mprefer-vector-width=256")
  endif()
endif()
set(_dsv41_cuda_xcomp_flag "")
if(_dsv41_host_opt_cuda_xcomp)
  string(JOIN "," _dsv41_xcomp_joined ${_dsv41_host_opt_cuda_xcomp})
  set(_dsv41_cuda_xcomp_flag "-Xcompiler=${_dsv41_xcomp_joined}")
endif()
set(_dsv41_cuda_ptxas_flag "")
if(STRATA_ENABLE_CUDA AND STRATA_DSV41_PTXAS_STATS)
  set(_dsv41_cuda_ptxas_flag "-Xptxas=-v,-warn-spills")
endif()

# Host-only core library (Q1_0 + cleanroom quant CPU lane + Direct-GGUF / 3-format Engram loader).
add_library(strata_dsv41_host STATIC
  ${_dsv41_q10_cpu_srcs}
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gg_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_direct_gguf.cpp"
)
target_include_directories(strata_dsv41_host PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_dsv41_engine_root}/include"
)
target_link_libraries(strata_dsv41_host PUBLIC strata_quant Threads::Threads)
if(MSVC)
  target_compile_options(strata_dsv41_host PRIVATE /utf-8)
elseif(_dsv41_host_opt_cxx)
  target_compile_options(strata_dsv41_host PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${_dsv41_host_opt_cxx}>)
endif()

# Host unit tests (build and run with zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  if(_dsv41_standalone)
    enable_testing()
  endif()
  add_executable(ds4_q10_test "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  target_link_libraries(ds4_q10_test PRIVATE strata_dsv41_host)
  if(MSVC)
    target_compile_options(ds4_q10_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_q10_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_test COMMAND ds4_q10_test)
endif()

# GPU targets (CUDA or AMD HIP): strata_dsv41_kernels, strata-dsv41, ds4_q10_cuda_test / ds4_q10_hip_test.
if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND NOT STRATA_HIP_GFX906)
  find_package(Threads REQUIRED)
  if(STRATA_ENABLE_HIP)
    set(_dsv41_hip_compat_dir "${_dsv41_engine_root}/include/strata/hip_compat")
    if(TARGET strata_hip_runtime)
      set(_dsv41_gpu_runtime strata_hip_runtime)
      set(_dsv41_gpu_blas ${STRATA_HIP_BLAS_TARGETS})
    else()
      add_library(strata_dsv41_hip_runtime INTERFACE)
      target_include_directories(strata_dsv41_hip_runtime BEFORE INTERFACE
        "${_dsv41_hip_compat_dir}"
        "${_dsv41_engine_root}/include")
      target_compile_definitions(strata_dsv41_hip_runtime INTERFACE STRATA_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
      if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(strata_dsv41_hip_runtime INTERFACE STRATA_WMMA_GFX11=1)
      endif()
      target_link_libraries(strata_dsv41_hip_runtime INTERFACE hip::host)
      file(TO_CMAKE_PATH "${_dsv41_hip_compat_dir}/cuda_runtime.h" _dsv41_hip_force_rt)
      if(MSVC)
        target_compile_options(strata_dsv41_hip_runtime INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/FI${_dsv41_hip_force_rt}>")
      else()
        target_compile_options(strata_dsv41_hip_runtime INTERFACE
          "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_dsv41_hip_force_rt}>")
      endif()
      target_compile_options(strata_dsv41_hip_runtime INTERFACE
        "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_dsv41_hip_force_rt}>")
      set(_dsv41_gpu_runtime strata_dsv41_hip_runtime)
      if(DEFINED _dsv41_hip_blas_targets)
        set(_dsv41_gpu_blas ${_dsv41_hip_blas_targets})
      else()
        set(_dsv41_gpu_blas roc::hipblas)
      endif()
    endif()
    file(TO_CMAKE_PATH "${_dsv41_engine_root}/include/strata/dsv41/hip_extra.h" _dsv41_hip_extra_hdr)
    set(_dsv41_gpu_cu_srcs
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
    )
    set_source_files_properties(${_dsv41_gpu_cu_srcs} PROPERTIES LANGUAGE HIP)
    if(EXISTS "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu")
      set_source_files_properties("${_dsv41_tests_dir}/ds4_q10_cuda_test.cu" PROPERTIES LANGUAGE HIP)
    endif()
  else()
    if(NOT TARGET CUDA::cudart)
      find_package(CUDAToolkit REQUIRED)
    endif()
    set(_dsv41_gpu_runtime CUDA::cudart)
    set(_dsv41_gpu_blas CUDA::cublas CUDA::cublasLt)
  endif()

  set(_dsv41_kernels_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_cpu.cpp"
  )
  if(NOT STRATA_ENABLE_HIP)
    list(APPEND _dsv41_kernels_srcs "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_legacy.cu")
  endif()
  add_library(strata_dsv41_kernels STATIC ${_dsv41_kernels_srcs})
  target_include_directories(strata_dsv41_kernels PUBLIC
    "${_dsv41_engine_root}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(strata_dsv41_kernels PUBLIC ${_dsv41_gpu_runtime})
  if(STRATA_ENABLE_HIP)
    target_compile_options(strata_dsv41_kernels PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
    )
  else()
    target_compile_options(strata_dsv41_kernels PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
      $<$<COMPILE_LANGUAGE:CXX>:${_dsv41_host_opt_cxx}>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_xcomp_flag}>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_ptxas_flag}>
    )
  endif()

  # Standalone HIP: compile RDNA3/3.5/4 WMMA dense prefill GEMM (wmma_gemm.cu + hip_unsloth_wmma.cu) when strata_prefill is absent.
  set(_dsv41_hip_extra_libs "")
  if(STRATA_ENABLE_HIP)
    if(TARGET strata_prefill)
      list(APPEND _dsv41_hip_extra_libs strata_prefill)
    elseif(EXISTS "${_dsv41_engine_root}/src/prefill/wmma_gemm.cu" AND EXISTS "${_dsv41_engine_root}/src/kernels/hip/hip_unsloth_wmma.cu")
      set(_dsv41_wmma_srcs
        "${_dsv41_engine_root}/src/prefill/wmma_gemm.cu"
        "${_dsv41_engine_root}/src/kernels/hip/hip_unsloth_wmma.cu"
      )
      set_source_files_properties(${_dsv41_wmma_srcs} PROPERTIES LANGUAGE HIP)
      add_library(strata_dsv41_hip_wmma STATIC ${_dsv41_wmma_srcs})
      target_include_directories(strata_dsv41_hip_wmma PUBLIC
        "${_dsv41_engine_root}/src/prefill"
        "${_dsv41_engine_root}/include"
      )
      target_link_libraries(strata_dsv41_hip_wmma PUBLIC ${_dsv41_gpu_runtime})
      list(APPEND _dsv41_hip_extra_libs strata_dsv41_hip_wmma)
    endif()
    if(WIN32)
      if(TARGET strata_core)
        list(APPEND _dsv41_hip_extra_libs strata_core)
      elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hip/ds4_hip_win_mem.cpp")
        add_library(strata_dsv41_hip_win_mem STATIC "${CMAKE_CURRENT_SOURCE_DIR}/hip/ds4_hip_win_mem.cpp")
        target_link_libraries(strata_dsv41_hip_win_mem PUBLIC ${_dsv41_gpu_runtime})
        list(APPEND _dsv41_hip_extra_libs strata_dsv41_hip_win_mem)
      endif()
      list(APPEND _dsv41_hip_extra_libs winmm)
    endif()
  endif()

  # Build ID for --version
  if(NOT STRATA_BUILD_ID AND EXISTS "${_dsv41_engine_root}/BUILD_ID")
    file(STRINGS "${_dsv41_engine_root}/BUILD_ID" STRATA_BUILD_ID LIMIT_COUNT 1)
  endif()
  if(NOT STRATA_BUILD_ID)
    execute_process(COMMAND git -C "${_dsv41_engine_root}" rev-parse --short=9 HEAD
      OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT STRATA_BUILD_ID)
    set(STRATA_BUILD_ID "dsv41")
  endif()

  add_executable(strata-dsv41
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf_cpu.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_packinfo.cpp"
    "${_dsv41_engine_root}/src/platform/io_priority.cpp"
  )
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
  target_include_directories(strata-dsv41 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
    "${_dsv41_engine_root}/src/prefill"
  )
  if(STRATA_ENABLE_HIP)
    target_compile_options(strata-dsv41 PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
    )
  else()
    target_compile_options(strata-dsv41 PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
      $<$<COMPILE_LANGUAGE:CXX>:${_dsv41_host_opt_cxx}>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_xcomp_flag}>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_ptxas_flag}>
    )
  endif()
  target_link_libraries(strata-dsv41 PRIVATE
    strata_dsv41_host
    strata_dsv41_kernels
    ${_dsv41_hip_extra_libs}
    ${_dsv41_gpu_runtime}
    ${_dsv41_gpu_blas}
    Threads::Threads
  )
  if(NOT WIN32 AND CMAKE_DL_LIBS)
    target_link_libraries(strata-dsv41 PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(strata-dsv41)
  endif()
  set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu")
    set(_dsv41_q10_gpu_test_name ds4_q10_cuda_test)
    if(STRATA_ENABLE_HIP)
      set(_dsv41_q10_gpu_test_name ds4_q10_hip_test)
    endif()
    add_executable(${_dsv41_q10_gpu_test_name}
      "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    target_include_directories(${_dsv41_q10_gpu_test_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    if(STRATA_ENABLE_HIP)
      target_compile_options(${_dsv41_q10_gpu_test_name} PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
      )
    else()
      target_compile_options(${_dsv41_q10_gpu_test_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
      )
    endif()
    target_link_libraries(${_dsv41_q10_gpu_test_name} PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      ${_dsv41_hip_extra_libs}
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(${_dsv41_q10_gpu_test_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ${_dsv41_q10_gpu_test_name} COMMAND ${_dsv41_q10_gpu_test_name})
    set_tests_properties(${_dsv41_q10_gpu_test_name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND EXISTS "${_dsv41_tests_dir}/ds4_s16_host_test.cu")
    add_executable(ds4_s16_host_test
      "${_dsv41_tests_dir}/ds4_s16_host_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    target_include_directories(ds4_s16_host_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_options(ds4_s16_host_test PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_xcomp_flag}>
      $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_ptxas_flag}>
    )
    target_link_libraries(ds4_s16_host_test PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(ds4_s16_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ds4_s16_host_test COMMAND ds4_s16_host_test)
    set_tests_properties(ds4_s16_host_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# Host multi-vendor architecture & policy unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  add_executable(ds4_mv_arch_test "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  target_include_directories(ds4_mv_arch_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_mv_arch_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_mv_arch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_mv_arch_test COMMAND ds4_mv_arch_test)
endif()

# Host shared VMM KV sub-chunk arena & TP=2 twin-skew balancer unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_kv_subarena_test.cpp")
  add_executable(ds4_kv_subarena_test "${_dsv41_tests_dir}/ds4_kv_subarena_test.cpp")
  target_include_directories(ds4_kv_subarena_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_kv_subarena_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_kv_subarena_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_kv_subarena_test COMMAND ds4_kv_subarena_test)
endif()

# Host pinned 2 MiB-hugepage L2 KV pool & multimodal prefix matcher unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_kv_host_pool_test.cpp")
  add_executable(ds4_kv_host_pool_test "${_dsv41_tests_dir}/ds4_kv_host_pool_test.cpp")
  target_include_directories(ds4_kv_host_pool_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_kv_host_pool_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_kv_host_pool_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_kv_host_pool_test COMMAND ds4_kv_host_pool_test)
endif()

# Host CPU/NUMA/THP/Engram/Prefill Wave S15B unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s15b_cpu_test.cpp")
  add_executable(ds4_s15b_cpu_test "${_dsv41_tests_dir}/ds4_s15b_cpu_test.cpp")
  target_include_directories(ds4_s15b_cpu_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_s15b_cpu_test PRIVATE strata_dsv41_host Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s15b_cpu_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s15b_cpu_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s15b_cpu_test COMMAND ds4_s15b_cpu_test)
endif()

# Host CPU/NUMA/Sparse-D2H/Host-SHM Wave S16 unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s16_cpu_test.cpp")
  add_executable(ds4_s16_cpu_test "${_dsv41_tests_dir}/ds4_s16_cpu_test.cpp")
  target_include_directories(ds4_s16_cpu_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_s16_cpu_test PRIVATE strata_dsv41_host Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s16_cpu_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s16_cpu_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s16_cpu_test COMMAND ds4_s16_cpu_test)
endif()

# Host Wave S16 VRAM reclaim, DSpark Q8_0, and HiSparse budget unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_vram_s16_test.cpp")
  add_executable(ds4_vram_s16_test "${_dsv41_tests_dir}/ds4_vram_s16_test.cpp")
  target_include_directories(ds4_vram_s16_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_vram_s16_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_vram_s16_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_vram_s16_test COMMAND ds4_vram_s16_test)
endif()

# Host Wave S17 VRAM reclaim, DSpark Q5_K, HiSparse sub-arena/evict guard & TP consensus unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_vram_s17_test.cpp")
  add_executable(ds4_vram_s17_test "${_dsv41_tests_dir}/ds4_vram_s17_test.cpp")
  target_include_directories(ds4_vram_s17_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_vram_s17_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_vram_s17_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_vram_s17_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_vram_s17_test COMMAND ds4_vram_s17_test)
endif()

# Host Wave S19 elastic CUDA VMM tail-slab reclaim & non-hanging run_dev_chunks unwind unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s19_vram_test.cpp")
  add_executable(ds4_s19_vram_test "${_dsv41_tests_dir}/ds4_s19_vram_test.cpp")
  target_include_directories(ds4_s19_vram_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_s19_vram_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s19_vram_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s19_vram_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s19_vram_test COMMAND ds4_s19_vram_test)
endif()

# Host Wave S16-Pipe unit test (REST 3-tier SA, PCTree, TETRIS budget, YOCO cone, EPxTP2; zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s16_pipe_test.cpp")
  add_executable(ds4_s16_pipe_test "${_dsv41_tests_dir}/ds4_s16_pipe_test.cpp")
  target_include_directories(ds4_s16_pipe_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s16_pipe_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s16_pipe_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s16_pipe_test COMMAND ds4_s16_pipe_test)
endif()


# Host Wave S18-H FusedDsparkGraph multi-slot eligibility, opt-in sync & cache unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s18_sync_policy_test.cpp")
  add_executable(ds4_s18_sync_policy_test "${_dsv41_tests_dir}/ds4_s18_sync_policy_test.cpp")
  target_include_directories(ds4_s18_sync_policy_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s18_sync_policy_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s18_sync_policy_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s18_sync_policy_test COMMAND ds4_s18_sync_policy_test)
endif()

# Wave S21 Track 7 MemOps-free CE + NV6 stage handoff policy & state-machine unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s21_handoff_test.cpp")
  add_executable(ds4_s21_handoff_test "${_dsv41_tests_dir}/ds4_s21_handoff_test.cpp")
  target_include_directories(ds4_s21_handoff_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s21_handoff_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s21_handoff_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s21_handoff_test COMMAND ds4_s21_handoff_test)
endif()

# Host Wave S19 Track 1 scheduling, mixed-tenant spec isolation & runaway guard test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s19_sched_test.cpp")
  add_executable(ds4_s19_sched_test "${_dsv41_tests_dir}/ds4_s19_sched_test.cpp")
  target_include_directories(ds4_s19_sched_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s19_sched_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s19_sched_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s19_sched_test COMMAND ds4_s19_sched_test)
endif()

# Host Wave S20 Track 4 hybrid batched-spec & FSG tap/multi-slot graph policy test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s20_sched_graph_test.cpp")
  add_executable(ds4_s20_sched_graph_test "${_dsv41_tests_dir}/ds4_s20_sched_graph_test.cpp")
  target_include_directories(ds4_s20_sched_graph_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s20_sched_graph_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s20_sched_graph_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s20_sched_graph_test COMMAND ds4_s20_sched_graph_test)
endif()

# Host Wave S20 Track 5 MLA split-KV partition, dispatch, TP indexer mask & merge unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s20_mla_test.cpp")
  add_executable(ds4_s20_mla_test "${_dsv41_tests_dir}/ds4_s20_mla_test.cpp")
  target_include_directories(ds4_s20_mla_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s20_mla_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s20_mla_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s20_mla_test COMMAND ds4_s20_mla_test)
endif()

# Host Wave S21 Track 1 layer-concentrated CPU expert placement policy test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s21_vram_concentrate_test.cpp")
  add_executable(ds4_s21_vram_concentrate_test "${_dsv41_tests_dir}/ds4_s21_vram_concentrate_test.cpp")
  target_include_directories(ds4_s21_vram_concentrate_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s21_vram_concentrate_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s21_vram_concentrate_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s21_vram_concentrate_test COMMAND ds4_s21_vram_concentrate_test)
endif()

# Host Wave S22-A IQ1_M / IQ2_S 0-VRAM BSOA repack, round-trip & 0-ULP parity test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s22_bsoa_iq_test.cpp")
  add_executable(ds4_s22_bsoa_iq_test "${_dsv41_tests_dir}/ds4_s22_bsoa_iq_test.cpp")
  target_include_directories(ds4_s22_bsoa_iq_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s22_bsoa_iq_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s22_bsoa_iq_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s22_bsoa_iq_test COMMAND ds4_s22_bsoa_iq_test)
endif()

# Host Wave S68-B CPU pool spin, AVX-512 lane reduction, NUMA whole-expert dispatch & B=8..64 hybrid spec test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s68_cpu_spec_test.cpp")
  add_executable(ds4_s68_cpu_spec_test "${_dsv41_tests_dir}/ds4_s68_cpu_spec_test.cpp")
  target_include_directories(ds4_s68_cpu_spec_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s68_cpu_spec_test PRIVATE cxx_std_20)
  target_link_libraries(ds4_s68_cpu_spec_test PRIVATE strata_dsv41_host Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s68_cpu_spec_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s68_cpu_spec_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s68_cpu_spec_test COMMAND ds4_s68_cpu_spec_test)
endif()

# Host Wave S66-B HiSparse ik-first active c_KV eviction, dynamic ik floor & feed_windows test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s66_hisparse_ik_test.cpp")
  add_executable(ds4_s66_hisparse_ik_test "${_dsv41_tests_dir}/ds4_s66_hisparse_ik_test.cpp")
  target_include_directories(ds4_s66_hisparse_ik_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s66_hisparse_ik_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s66_hisparse_ik_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s66_hisparse_ik_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s66_hisparse_ik_test COMMAND ds4_s66_hisparse_ik_test)
endif()

# Host Wave S27 persistent NVMe L3 KV cache test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s68_vmm_ckv_test.cpp")
  add_executable(ds4_s68_vmm_ckv_test "${_dsv41_tests_dir}/ds4_s68_vmm_ckv_test.cpp")
  target_include_directories(ds4_s68_vmm_ckv_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s68_vmm_ckv_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s68_vmm_ckv_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s68_vmm_ckv_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s68_vmm_ckv_test COMMAND ds4_s68_vmm_ckv_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s66_sel_partition_test.cpp")
  add_executable(ds4_s66_sel_partition_test "${_dsv41_tests_dir}/ds4_s66_sel_partition_test.cpp")
  target_include_directories(ds4_s66_sel_partition_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s66_sel_partition_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s66_sel_partition_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s66_sel_partition_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s66_sel_partition_test COMMAND ds4_s66_sel_partition_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s66_prefix_l2_test.cpp")
  add_executable(ds4_s66_prefix_l2_test "${_dsv41_tests_dir}/ds4_s66_prefix_l2_test.cpp")
  target_include_directories(ds4_s66_prefix_l2_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s66_prefix_l2_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s66_prefix_l2_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s66_prefix_l2_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s66_prefix_l2_test COMMAND ds4_s66_prefix_l2_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s66_prefill_sched_test.cpp")
  add_executable(ds4_s66_prefill_sched_test "${_dsv41_tests_dir}/ds4_s66_prefill_sched_test.cpp")
  target_include_directories(ds4_s66_prefill_sched_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_features(ds4_s66_prefill_sched_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s66_prefill_sched_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s66_prefill_sched_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s66_prefill_sched_test COMMAND ds4_s66_prefill_sched_test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s68_prefill_test.cpp")
  add_executable(ds4_s68_prefill_test "${_dsv41_tests_dir}/ds4_s68_prefill_test.cpp")
  target_include_directories(ds4_s68_prefill_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_features(ds4_s68_prefill_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s68_prefill_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s68_prefill_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s68_prefill_test COMMAND ds4_s68_prefill_test)
endif()

# Host Wave S69-C2/J3/E REST AdaptK, Short-Delta Chunking & O(N) LineFramer/Marks test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s69_rest_shortdelta_test.cpp")
  add_executable(ds4_s69_rest_shortdelta_test "${_dsv41_tests_dir}/ds4_s69_rest_shortdelta_test.cpp")
  target_include_directories(ds4_s69_rest_shortdelta_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_features(ds4_s69_rest_shortdelta_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s69_rest_shortdelta_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s69_rest_shortdelta_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s69_rest_shortdelta_test COMMAND ds4_s69_rest_shortdelta_test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s65_engram_huge1g_budget_test.cpp")
  add_executable(ds4_s65_engram_huge1g_budget_test "${_dsv41_tests_dir}/ds4_s65_engram_huge1g_budget_test.cpp")
  target_include_directories(ds4_s65_engram_huge1g_budget_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s65_engram_huge1g_budget_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s65_engram_huge1g_budget_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s65_engram_huge1g_budget_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s65_engram_huge1g_budget_test COMMAND ds4_s65_engram_huge1g_budget_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s64_defaults_test.cpp")
  add_executable(ds4_s64_defaults_test "${_dsv41_tests_dir}/ds4_s64_defaults_test.cpp")
  target_include_directories(ds4_s64_defaults_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s64_defaults_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s64_defaults_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s64_defaults_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s64_defaults_test COMMAND ds4_s64_defaults_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s63_bsoa_4cta_test.cpp")
  add_executable(ds4_s63_bsoa_4cta_test "${_dsv41_tests_dir}/ds4_s63_bsoa_4cta_test.cpp")
  target_include_directories(ds4_s63_bsoa_4cta_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s63_bsoa_4cta_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s63_bsoa_4cta_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s63_bsoa_4cta_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s63_bsoa_4cta_test COMMAND ds4_s63_bsoa_4cta_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s62_local_kv_and_mixed_test.cpp")
  add_executable(ds4_s62_local_kv_and_mixed_test "${_dsv41_tests_dir}/ds4_s62_local_kv_and_mixed_test.cpp")
  target_include_directories(ds4_s62_local_kv_and_mixed_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s62_local_kv_and_mixed_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s62_local_kv_and_mixed_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s62_local_kv_and_mixed_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s62_local_kv_and_mixed_test COMMAND ds4_s62_local_kv_and_mixed_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s61_vision_cache_test.cpp")
  add_executable(ds4_s61_vision_cache_test "${_dsv41_tests_dir}/ds4_s61_vision_cache_test.cpp")
  target_include_directories(ds4_s61_vision_cache_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s61_vision_cache_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s61_vision_cache_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s61_vision_cache_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s61_vision_cache_test COMMAND ds4_s61_vision_cache_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s60_tail_merge_test.cpp")
  add_executable(ds4_s60_tail_merge_test "${_dsv41_tests_dir}/ds4_s60_tail_merge_test.cpp")
  target_include_directories(ds4_s60_tail_merge_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s60_tail_merge_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s60_tail_merge_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s60_tail_merge_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s60_tail_merge_test COMMAND ds4_s60_tail_merge_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s59_pair0_mtp_l39_test.cpp")
  add_executable(ds4_s59_pair0_mtp_l39_test "${_dsv41_tests_dir}/ds4_s59_pair0_mtp_l39_test.cpp")
  target_include_directories(ds4_s59_pair0_mtp_l39_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s59_pair0_mtp_l39_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s59_pair0_mtp_l39_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s59_pair0_mtp_l39_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s59_pair0_mtp_l39_test COMMAND ds4_s59_pair0_mtp_l39_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s58_pair0_asym_test.cpp")
  add_executable(ds4_s58_pair0_asym_test "${_dsv41_tests_dir}/ds4_s58_pair0_asym_test.cpp")
  target_include_directories(ds4_s58_pair0_asym_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s58_pair0_asym_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s58_pair0_asym_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s58_pair0_asym_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s58_pair0_asym_test COMMAND ds4_s58_pair0_asym_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s57_pigeonhole_grid_test.cpp")
  add_executable(ds4_s57_pigeonhole_grid_test "${_dsv41_tests_dir}/ds4_s57_pigeonhole_grid_test.cpp")
  target_include_directories(ds4_s57_pigeonhole_grid_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s57_pigeonhole_grid_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s57_pigeonhole_grid_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s57_pigeonhole_grid_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s57_pigeonhole_grid_test COMMAND ds4_s57_pigeonhole_grid_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s56_wmma_unshadow_test.cpp")
  add_executable(ds4_s56_wmma_unshadow_test "${_dsv41_tests_dir}/ds4_s56_wmma_unshadow_test.cpp")
  target_include_directories(ds4_s56_wmma_unshadow_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s56_wmma_unshadow_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s56_wmma_unshadow_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s56_wmma_unshadow_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s56_wmma_unshadow_test COMMAND ds4_s56_wmma_unshadow_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s55_big_runset2_test.cpp")
  add_executable(ds4_s55_big_runset2_test "${_dsv41_tests_dir}/ds4_s55_big_runset2_test.cpp")
  target_include_directories(ds4_s55_big_runset2_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s55_big_runset2_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s55_big_runset2_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s55_big_runset2_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s55_big_runset2_test COMMAND ds4_s55_big_runset2_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s54_big_runset_test.cpp")
  add_executable(ds4_s54_big_runset_test "${_dsv41_tests_dir}/ds4_s54_big_runset_test.cpp")
  target_include_directories(ds4_s54_big_runset_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s54_big_runset_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s54_big_runset_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s54_big_runset_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s54_big_runset_test COMMAND ds4_s54_big_runset_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s53_vec4_kernels_test.cpp")
  add_executable(ds4_s53_vec4_kernels_test "${_dsv41_tests_dir}/ds4_s53_vec4_kernels_test.cpp")
  target_include_directories(ds4_s53_vec4_kernels_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s53_vec4_kernels_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s53_vec4_kernels_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s53_vec4_kernels_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s53_vec4_kernels_test COMMAND ds4_s53_vec4_kernels_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s52_lt_fullwarm_test.cpp")
  add_executable(ds4_s52_lt_fullwarm_test "${_dsv41_tests_dir}/ds4_s52_lt_fullwarm_test.cpp")
  target_include_directories(ds4_s52_lt_fullwarm_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s52_lt_fullwarm_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s52_lt_fullwarm_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s52_lt_fullwarm_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s52_lt_fullwarm_test COMMAND ds4_s52_lt_fullwarm_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s51_lt_prewarm_test.cpp")
  add_executable(ds4_s51_lt_prewarm_test "${_dsv41_tests_dir}/ds4_s51_lt_prewarm_test.cpp")
  target_include_directories(ds4_s51_lt_prewarm_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s51_lt_prewarm_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s51_lt_prewarm_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s51_lt_prewarm_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s51_lt_prewarm_test COMMAND ds4_s51_lt_prewarm_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s50_concat_gemm_test.cpp")
  add_executable(ds4_s50_concat_gemm_test "${_dsv41_tests_dir}/ds4_s50_concat_gemm_test.cpp")
  target_include_directories(ds4_s50_concat_gemm_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s50_concat_gemm_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s50_concat_gemm_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s50_concat_gemm_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s50_concat_gemm_test COMMAND ds4_s50_concat_gemm_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s49_hbm_fusion_test.cpp")
  add_executable(ds4_s49_hbm_fusion_test "${_dsv41_tests_dir}/ds4_s49_hbm_fusion_test.cpp")
  target_include_directories(ds4_s49_hbm_fusion_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s49_hbm_fusion_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s49_hbm_fusion_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s49_hbm_fusion_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s49_hbm_fusion_test COMMAND ds4_s49_hbm_fusion_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s48_woa_batch_test.cpp")
  add_executable(ds4_s48_woa_batch_test "${_dsv41_tests_dir}/ds4_s48_woa_batch_test.cpp")
  target_include_directories(ds4_s48_woa_batch_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s48_woa_batch_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s48_woa_batch_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s48_woa_batch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s48_woa_batch_test COMMAND ds4_s48_woa_batch_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s47_multiword_test.cpp")
  add_executable(ds4_s47_multiword_test "${_dsv41_tests_dir}/ds4_s47_multiword_test.cpp")
  target_include_directories(ds4_s47_multiword_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s47_multiword_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s47_multiword_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s47_multiword_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s47_multiword_test COMMAND ds4_s47_multiword_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s46_volta_test.cpp")
  add_executable(ds4_s46_volta_test "${_dsv41_tests_dir}/ds4_s46_volta_test.cpp")
  target_include_directories(ds4_s46_volta_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s46_volta_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s46_volta_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s46_volta_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s46_volta_test COMMAND ds4_s46_volta_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s45_bsoa_swap_ram_test.cpp")
  add_executable(ds4_s45_bsoa_swap_ram_test "${_dsv41_tests_dir}/ds4_s45_bsoa_swap_ram_test.cpp")
  target_include_directories(ds4_s45_bsoa_swap_ram_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s45_bsoa_swap_ram_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s45_bsoa_swap_ram_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s45_bsoa_swap_ram_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s45_bsoa_swap_ram_test COMMAND ds4_s45_bsoa_swap_ram_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s44_yoco_short_test.cpp")
  add_executable(ds4_s44_yoco_short_test "${_dsv41_tests_dir}/ds4_s44_yoco_short_test.cpp")
  target_include_directories(ds4_s44_yoco_short_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s44_yoco_short_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s44_yoco_short_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s44_yoco_short_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s44_yoco_short_test COMMAND ds4_s44_yoco_short_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s43_bsoa_dispatch_test.cpp")
  add_executable(ds4_s43_bsoa_dispatch_test "${_dsv41_tests_dir}/ds4_s43_bsoa_dispatch_test.cpp")
  target_include_directories(ds4_s43_bsoa_dispatch_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s43_bsoa_dispatch_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s43_bsoa_dispatch_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s43_bsoa_dispatch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s43_bsoa_dispatch_test COMMAND ds4_s43_bsoa_dispatch_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s42_fp16_direct_handoff_test.cpp")
  add_executable(ds4_s42_fp16_direct_handoff_test "${_dsv41_tests_dir}/ds4_s42_fp16_direct_handoff_test.cpp")
  target_include_directories(ds4_s42_fp16_direct_handoff_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s42_fp16_direct_handoff_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s42_fp16_direct_handoff_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s42_fp16_direct_handoff_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s42_fp16_direct_handoff_test COMMAND ds4_s42_fp16_direct_handoff_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s41_gpu_stream_handoff_test.cpp")
  add_executable(ds4_s41_gpu_stream_handoff_test "${_dsv41_tests_dir}/ds4_s41_gpu_stream_handoff_test.cpp")
  target_include_directories(ds4_s41_gpu_stream_handoff_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s41_gpu_stream_handoff_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s41_gpu_stream_handoff_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s41_gpu_stream_handoff_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s41_gpu_stream_handoff_test COMMAND ds4_s41_gpu_stream_handoff_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s40_mhc_1cta_test.cpp")
  add_executable(ds4_s40_mhc_1cta_test "${_dsv41_tests_dir}/ds4_s40_mhc_1cta_test.cpp")
  target_include_directories(ds4_s40_mhc_1cta_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s40_mhc_1cta_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s40_mhc_1cta_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s40_mhc_1cta_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s40_mhc_1cta_test COMMAND ds4_s40_mhc_1cta_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s39_vec_and_router_test.cpp")
  add_executable(ds4_s39_vec_and_router_test "${_dsv41_tests_dir}/ds4_s39_vec_and_router_test.cpp")
  target_include_directories(ds4_s39_vec_and_router_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s39_vec_and_router_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s39_vec_and_router_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s39_vec_and_router_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s39_vec_and_router_test COMMAND ds4_s39_vec_and_router_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s38_p2p_fence_test.cpp")
  add_executable(ds4_s38_p2p_fence_test "${_dsv41_tests_dir}/ds4_s38_p2p_fence_test.cpp")
  target_include_directories(ds4_s38_p2p_fence_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s38_p2p_fence_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s38_p2p_fence_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s38_p2p_fence_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s38_p2p_fence_test COMMAND ds4_s38_p2p_fence_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s37_decode_handoff_test.cpp")
  add_executable(ds4_s37_decode_handoff_test "${_dsv41_tests_dir}/ds4_s37_decode_handoff_test.cpp")
  target_include_directories(ds4_s37_decode_handoff_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s37_decode_handoff_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s37_decode_handoff_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s37_decode_handoff_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s37_decode_handoff_test COMMAND ds4_s37_decode_handoff_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s36_sampling_and_splitk_test.cpp")
  add_executable(ds4_s36_sampling_and_splitk_test "${_dsv41_tests_dir}/ds4_s36_sampling_and_splitk_test.cpp")
  target_include_directories(ds4_s36_sampling_and_splitk_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s36_sampling_and_splitk_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s36_sampling_and_splitk_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s36_sampling_and_splitk_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s36_sampling_and_splitk_test COMMAND ds4_s36_sampling_and_splitk_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s35_head_p2p_and_reprobe_test.cpp")
  add_executable(ds4_s35_head_p2p_and_reprobe_test "${_dsv41_tests_dir}/ds4_s35_head_p2p_and_reprobe_test.cpp")
  target_include_directories(ds4_s35_head_p2p_and_reprobe_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s35_head_p2p_and_reprobe_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s35_head_p2p_and_reprobe_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s35_head_p2p_and_reprobe_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s35_head_p2p_and_reprobe_test COMMAND ds4_s35_head_p2p_and_reprobe_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s34_ar_p2p_test.cpp")
  add_executable(ds4_s34_ar_p2p_test "${_dsv41_tests_dir}/ds4_s34_ar_p2p_test.cpp")
  target_include_directories(ds4_s34_ar_p2p_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s34_ar_p2p_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s34_ar_p2p_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s34_ar_p2p_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s34_ar_p2p_test COMMAND ds4_s34_ar_p2p_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s33_l2_restore_test.cpp")
  add_executable(ds4_s33_l2_restore_test "${_dsv41_tests_dir}/ds4_s33_l2_restore_test.cpp")
  target_include_directories(ds4_s33_l2_restore_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s33_l2_restore_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s33_l2_restore_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s33_l2_restore_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s33_l2_restore_test COMMAND ds4_s33_l2_restore_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s32_head_single_read_test.cpp")
  add_executable(ds4_s32_head_single_read_test "${_dsv41_tests_dir}/ds4_s32_head_single_read_test.cpp")
  target_include_directories(ds4_s32_head_single_read_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s32_head_single_read_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s32_head_single_read_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s32_head_single_read_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s32_head_single_read_test COMMAND ds4_s32_head_single_read_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s31_swa_boundary_test.cpp")
  add_executable(ds4_s31_swa_boundary_test "${_dsv41_tests_dir}/ds4_s31_swa_boundary_test.cpp")
  target_include_directories(ds4_s31_swa_boundary_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s31_swa_boundary_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s31_swa_boundary_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s31_swa_boundary_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s31_swa_boundary_test COMMAND ds4_s31_swa_boundary_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s30_prefetch_and_topk_test.cpp")
  add_executable(ds4_s30_prefetch_and_topk_test "${_dsv41_tests_dir}/ds4_s30_prefetch_and_topk_test.cpp")
  target_include_directories(ds4_s30_prefetch_and_topk_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s30_prefetch_and_topk_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s30_prefetch_and_topk_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s30_prefetch_and_topk_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s30_prefetch_and_topk_test COMMAND ds4_s30_prefetch_and_topk_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s29_handoff_fp16_test.cpp")
  add_executable(ds4_s29_handoff_fp16_test "${_dsv41_tests_dir}/ds4_s29_handoff_fp16_test.cpp")
  target_include_directories(ds4_s29_handoff_fp16_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s29_handoff_fp16_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s29_handoff_fp16_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s29_handoff_fp16_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s29_handoff_fp16_test COMMAND ds4_s29_handoff_fp16_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s28_store_numa_test.cpp")
  add_executable(ds4_s28_store_numa_test "${_dsv41_tests_dir}/ds4_s28_store_numa_test.cpp")
  target_include_directories(ds4_s28_store_numa_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_features(ds4_s28_store_numa_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s28_store_numa_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s28_store_numa_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s28_store_numa_test COMMAND ds4_s28_store_numa_test)
endif()
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s27_kv_l3_test.cpp")
  add_executable(ds4_s27_kv_l3_test "${_dsv41_tests_dir}/ds4_s27_kv_l3_test.cpp")
  target_include_directories(ds4_s27_kv_l3_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s27_kv_l3_test PRIVATE cxx_std_20)
  target_link_libraries(ds4_s27_kv_l3_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s27_kv_l3_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s27_kv_l3_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s27_kv_l3_test COMMAND ds4_s27_kv_l3_test)
endif()
# Host Wave S67-A O_DIRECT striped pread & chained SHA-256 radix L3 dedup test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s67_l3_radix_test.cpp")
  add_executable(ds4_s67_l3_radix_test "${_dsv41_tests_dir}/ds4_s67_l3_radix_test.cpp")
  target_include_directories(ds4_s67_l3_radix_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s67_l3_radix_test PRIVATE cxx_std_20)
  target_link_libraries(ds4_s67_l3_radix_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_s67_l3_radix_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s67_l3_radix_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s67_l3_radix_test COMMAND ds4_s67_l3_radix_test)
endif()

# Host Wave S68 Track D (voltasm-inspired) batched attn_sel, asymmetric V8 head split & P2P watchdog test (zero GPU required).
# Host Wave S69 GV100 (sm_70) stack reclaim, uniform carveout & widened CTA policy test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s69_gv100_policy_test.cpp")
  add_executable(ds4_s69_gv100_policy_test "${_dsv41_tests_dir}/ds4_s69_gv100_policy_test.cpp")
  target_include_directories(ds4_s69_gv100_policy_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s69_gv100_policy_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s69_gv100_policy_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s69_gv100_policy_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s69_gv100_policy_test COMMAND ds4_s69_gv100_policy_test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s68_voltasm_test.cpp")
  add_executable(ds4_s68_voltasm_test "${_dsv41_tests_dir}/ds4_s68_voltasm_test.cpp")
  target_include_directories(ds4_s68_voltasm_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s68_voltasm_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s68_voltasm_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s68_voltasm_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s68_voltasm_test COMMAND ds4_s68_voltasm_test)
endif()

# Host Wave S69-VMM invariant precheck, fatal VA resolver, Stop/Yield & topk bounds math test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s69_vmm_guard_test.cpp")
  add_executable(ds4_s69_vmm_guard_test "${_dsv41_tests_dir}/ds4_s69_vmm_guard_test.cpp")
  target_include_directories(ds4_s69_vmm_guard_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_features(ds4_s69_vmm_guard_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s69_vmm_guard_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s69_vmm_guard_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s69_vmm_guard_test COMMAND ds4_s69_vmm_guard_test)

add_executable(ds4_s70_prefill_test
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/dsv41/ds4_s70_prefill_test.cpp
)
target_include_directories(ds4_s70_prefill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(ds4_s70_prefill_test PRIVATE cxx_std_20)
add_test(NAME ds4_s70_prefill_test COMMAND ds4_s70_prefill_test)
endif()

# Host Wave S26 zero-disk-wait TP=2 ExpertStore & tail_bak coverage test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s26_store_tail_test.cpp")
  add_executable(ds4_s26_store_tail_test "${_dsv41_tests_dir}/ds4_s26_store_tail_test.cpp")
  target_include_directories(ds4_s26_store_tail_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s26_store_tail_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s26_store_tail_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s26_store_tail_test COMMAND ds4_s26_store_tail_test)
endif()

# Host Wave S25 SM70 regrouped indexer & HorizonKV spilled-c_KV gather planner test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s25_idx_spill_test.cpp")
  add_executable(ds4_s25_idx_spill_test "${_dsv41_tests_dir}/ds4_s25_idx_spill_test.cpp")
  target_include_directories(ds4_s25_idx_spill_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s25_idx_spill_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s25_idx_spill_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s25_idx_spill_test COMMAND ds4_s25_idx_spill_test)
endif()

# Host Wave S24 4-stage looped-pipeline feed_windows planner test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s24_pipe_feed_test.cpp")
  add_executable(ds4_s24_pipe_feed_test "${_dsv41_tests_dir}/ds4_s24_pipe_feed_test.cpp")
  target_include_directories(ds4_s24_pipe_feed_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s24_pipe_feed_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s24_pipe_feed_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s24_pipe_feed_test COMMAND ds4_s24_pipe_feed_test)
endif()

# Host Wave S23 active spilled-slot HBM2 auto-promotion & proactive L2 parking test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s23_vmm_promote_test.cpp")
  add_executable(ds4_s23_vmm_promote_test "${_dsv41_tests_dir}/ds4_s23_vmm_promote_test.cpp")
  target_include_directories(ds4_s23_vmm_promote_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s23_vmm_promote_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s23_vmm_promote_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s23_vmm_promote_test COMMAND ds4_s23_vmm_promote_test)
endif()

# Host Wave S22-B zero-staging prefill AR + VRAM reclaim policy, 0-ULP parity & WAR barrier test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s22_prefill_ar_test.cpp")
  add_executable(ds4_s22_prefill_ar_test "${_dsv41_tests_dir}/ds4_s22_prefill_ar_test.cpp")
  target_include_directories(ds4_s22_prefill_ar_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_s22_prefill_ar_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s22_prefill_ar_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s22_prefill_ar_test COMMAND ds4_s22_prefill_ar_test)
endif()

# Wave S17 StreamMemOps + Copy-Engine TBO + Fused DSpark Graph CUDA test.
if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND EXISTS "${_dsv41_tests_dir}/ds4_s17_sync_test.cu")
  add_executable(ds4_s17_sync_test "${_dsv41_tests_dir}/ds4_s17_sync_test.cu")
  target_include_directories(ds4_s17_sync_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_compile_options(ds4_s17_sync_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_xcomp_flag}>
    $<$<COMPILE_LANGUAGE:CUDA>:${_dsv41_cuda_ptxas_flag}>
  )
  target_link_libraries(ds4_s17_sync_test PRIVATE CUDA::cudart CUDA::cublas Threads::Threads ${CMAKE_DL_LIBS})
  set_target_properties(ds4_s17_sync_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME ds4_s17_sync_test COMMAND ds4_s17_sync_test)
  set_tests_properties(ds4_s17_sync_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Wave S69-H2 pure-CPU batched & 2-stage Split-V sampled decode test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s69_splitv_sample_test.cpp")
  add_executable(ds4_s69_splitv_sample_test "${_dsv41_tests_dir}/ds4_s69_splitv_sample_test.cpp")
  target_include_directories(ds4_s69_splitv_sample_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_features(ds4_s69_splitv_sample_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s69_splitv_sample_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s69_splitv_sample_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s69_splitv_sample_test COMMAND ds4_s69_splitv_sample_test)
endif()

# Wave S71-E/A pure-CPU DSpark dead-expert pruning + DS4META3 picture slot test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s71_dspark_keep_test.cpp")
  add_executable(ds4_s71_dspark_keep_test "${_dsv41_tests_dir}/ds4_s71_dspark_keep_test.cpp")
  target_include_directories(ds4_s71_dspark_keep_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_features(ds4_s71_dspark_keep_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s71_dspark_keep_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s71_dspark_keep_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s71_dspark_keep_test COMMAND ds4_s71_dspark_keep_test)
endif()

# Wave S71-F pure-CPU 1214 BOS-sink router guard test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_s71_sink_guard_test.cpp")
  add_executable(ds4_s71_sink_guard_test "${_dsv41_tests_dir}/ds4_s71_sink_guard_test.cpp")
  target_include_directories(ds4_s71_sink_guard_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_features(ds4_s71_sink_guard_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ds4_s71_sink_guard_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_s71_sink_guard_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_s71_sink_guard_test COMMAND ds4_s71_sink_guard_test)
endif()

# Cleanroom multi-vendor backends (Apple Metal + AMD HIP 4-arch + Intel SYCL Xe2).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dsv41_multivendor.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/dsv41_multivendor.cmake")
endif()
