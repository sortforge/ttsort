cmake_minimum_required(VERSION 3.16)
project(ttsort
    VERSION 0.2.0
    DESCRIPTION "Constant-time SIMD sorting, selection, and compaction"
    HOMEPAGE_URL "https://github.com/sortforge/ttsort"
    LANGUAGES C
)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(TTSORT_NO_MALLOC "Disable heap allocations (use O(1)-space / caller-scratch paths)" OFF)
set(TTSORT_MAX_STACK_BYTES "" CACHE STRING "Optional cap on internal stack scratch bytes")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(TTSORT_IS_TOP_LEVEL ON)
else()
    set(TTSORT_IS_TOP_LEVEL OFF)
endif()
option(TTSORT_BUILD_TESTS "Build ttsort tests" ${TTSORT_IS_TOP_LEVEL})

add_library(ttsort
    src/ttsort_dispatch.c
    src/ttsort_portable.c
)
add_library(ttsort::ttsort ALIAS ttsort)

set_target_properties(ttsort PROPERTIES
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}"
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

include(GNUInstallDirs)

target_include_directories(ttsort
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(BUILD_SHARED_LIBS)
    target_compile_definitions(ttsort PRIVATE TTSORT_BUILDING PUBLIC TTSORT_SHARED)
endif()

if(TTSORT_NO_MALLOC)
    target_compile_definitions(ttsort PRIVATE TTSORT_NO_MALLOC)
endif()

if(NOT "${TTSORT_MAX_STACK_BYTES}" STREQUAL "")
    target_compile_definitions(ttsort PRIVATE "TTSORT_MAX_STACK_BYTES=${TTSORT_MAX_STACK_BYTES}")
endif()

if(NOT MSVC)
    # Enforce optimization for Debug and unspecified build types so branchless CT codegen holds.
    target_compile_options(ttsort PRIVATE
        -fno-strict-aliasing
        -fvisibility=hidden
        $<$<OR:$<CONFIG:Debug>,$<CONFIG:>>:-O2>
    )
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    target_sources(ttsort PRIVATE src/ttsort_sse42.c src/ttsort_avx2.c src/ttsort_avx512.c)
    set_source_files_properties(src/ttsort_dispatch.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_SSE42;TTSORT_ENABLE_AVX2;TTSORT_ENABLE_AVX512"
    )
    set_source_files_properties(src/ttsort_sse42.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_SSE42"
    )
    set_source_files_properties(src/ttsort_avx2.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_AVX2"
    )
    set_source_files_properties(src/ttsort_avx512.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_AVX2;TTSORT_ENABLE_AVX512"
    )
    if(MSVC)
        set_source_files_properties(src/ttsort_avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(src/ttsort_avx512.c PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(src/ttsort_sse42.c PROPERTIES COMPILE_OPTIONS "-msse4.2")
        set_source_files_properties(src/ttsort_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
        set_source_files_properties(src/ttsort_avx512.c PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vl;-mavx512dq;-mavx512bw")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_sources(ttsort PRIVATE src/ttsort_neon.c)
    set_source_files_properties(src/ttsort_neon.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_NEON"
    )
    if(NOT APPLE AND NOT MSVC)
        target_sources(ttsort PRIVATE src/ttsort_sve.c)
        set_source_files_properties(src/ttsort_dispatch.c PROPERTIES
            COMPILE_DEFINITIONS "TTSORT_ENABLE_NEON;TTSORT_ENABLE_SVE"
        )
        set_source_files_properties(src/ttsort_sve.c PROPERTIES
            COMPILE_DEFINITIONS "TTSORT_ENABLE_SVE"
            COMPILE_OPTIONS "-march=armv8-a+sve"
        )
    else()
        set_source_files_properties(src/ttsort_dispatch.c PROPERTIES
            COMPILE_DEFINITIONS "TTSORT_ENABLE_NEON"
        )
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64$")
    target_sources(ttsort PRIVATE src/ttsort_rvv.c)
    set_source_files_properties(src/ttsort_dispatch.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_RVV"
    )
    set_source_files_properties(src/ttsort_rvv.c PROPERTIES
        COMPILE_DEFINITIONS "TTSORT_ENABLE_RVV"
        COMPILE_OPTIONS "-march=rv64gcv"
    )
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^wasm")
    option(TTSORT_WASM_SIMD128 "Enable WebAssembly SIMD128 backend" ON)
    if(TTSORT_WASM_SIMD128)
        target_sources(ttsort PRIVATE src/ttsort_wasm128.c)
        set_source_files_properties(src/ttsort_dispatch.c src/ttsort_wasm128.c PROPERTIES
            COMPILE_DEFINITIONS "TTSORT_ENABLE_WASM128"
            COMPILE_OPTIONS "-msimd128"
        )
    endif()
endif()

include(CMakePackageConfigHelpers)

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(TTSORT_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
    set(TTSORT_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(TTSORT_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    set(TTSORT_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()

configure_file(ttsort.pc.in "${CMAKE_CURRENT_BINARY_DIR}/ttsort.pc" @ONLY)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ttsortConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
)

install(TARGETS ttsort EXPORT ttsortTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(FILES include/ttsort.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ttsort.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
install(EXPORT ttsortTargets
    FILE ttsortConfig.cmake
    NAMESPACE ttsort::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ttsort"
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ttsortConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ttsort"
)

if(TTSORT_BUILD_TESTS)
    enable_testing()
    add_executable(test_ttsort tests/test_ttsort.c)
    target_include_directories(test_ttsort PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_ttsort PRIVATE ttsort)
    if(UNIX)
        target_link_libraries(test_ttsort PRIVATE m)
    endif()
    add_test(NAME ttsort_tests COMMAND test_ttsort)
    if(UNIX)
        add_executable(test_oob tests/test_oob.c)
        target_include_directories(test_oob PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(test_oob PRIVATE ttsort)
        add_test(NAME ttsort_oob COMMAND test_oob)
    endif()
endif()
