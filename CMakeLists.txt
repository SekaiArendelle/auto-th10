cmake_minimum_required(VERSION 3.26)

project(auto_th10 VERSION 0.1.0 LANGUAGES C)

if(NOT WIN32)
    message(FATAL_ERROR "auto-th10 currently supports Windows only")
endif()

option(AUTO_TH10_BUILD_PYTHON "Build the CPython extension" ON)
option(AUTO_TH10_BUILD_TESTS "Build C tests" ON)
option(AUTO_TH10_BUILD_TOOLS "Build the TH10 and TH11 command line drivers" ON)

# Exhaustive enum switches omit default; partial matches opt out explicitly.
if(CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    add_compile_options(-Werror=switch)
endif()

add_library(th10_core STATIC
    src/th10/capture.c
    src/th10/input.c
    src/th10/input_bridge.c
    src/th10/memory.c
    src/th10/session.c
    src/th10/snapshot.c
    src/th10/state.c
)
target_compile_features(th10_core PUBLIC c_std_17)
target_include_directories(th10_core
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_link_libraries(th10_core PRIVATE kernel32 user32 imm32 advapi32)
set_target_properties(th10_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(th10_core PRIVATE /W4 /utf-8)
else()
    target_compile_options(th10_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

foreach(game IN ITEMS th11 th15)
    add_library(${game}_core STATIC
        src/${game}/session.c
        src/${game}/input.c
        src/${game}/snapshot.c
    )
    target_compile_features(${game}_core PUBLIC c_std_17)
    target_include_directories(${game}_core PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
    target_link_libraries(${game}_core PRIVATE kernel32 user32 advapi32)
    set_target_properties(${game}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(${game}_core PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${game}_core PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()

if(AUTO_TH10_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    Python3_add_library(_native MODULE WITH_SOABI python/auto_th10/_native.c)
    target_compile_features(_native PRIVATE c_std_17)
    target_link_libraries(_native PRIVATE th10_core)
    target_include_directories(_native PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    foreach(game IN ITEMS th11 th15)
        Python3_add_library(${game}_native MODULE WITH_SOABI python/auto_${game}/_native.c)
        target_link_libraries(${game}_native PRIVATE ${game}_core)
        set_target_properties(${game}_native PROPERTIES
            OUTPUT_NAME _native
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/auto_${game}"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/auto_${game}"
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/auto_${game}"
        )
    endforeach()
    if(MSVC)
        # Official Windows Python builds use the release CRT, including when the
        # extension itself is compiled with debug information.
        set_property(TARGET _native th11_native th15_native PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
        target_compile_options(_native PRIVATE /U_DEBUG)
        target_compile_options(th11_native PRIVATE /U_DEBUG)
        target_compile_options(th15_native PRIVATE /U_DEBUG)
    endif()
    install(TARGETS _native LIBRARY DESTINATION auto_th10 RUNTIME DESTINATION auto_th10)
    install(TARGETS th11_native LIBRARY DESTINATION auto_th11 RUNTIME DESTINATION auto_th11)
    install(TARGETS th15_native LIBRARY DESTINATION auto_th15 RUNTIME DESTINATION auto_th15)
    install(FILES python/auto_th15/__init__.py python/auto_th15/env.py python/auto_th15/session.py
        python/auto_th15/types.py DESTINATION auto_th15)
    install(FILES python/auto_th/__init__.py DESTINATION auto_th)
    install(FILES
        python/auto_th11/__init__.py
        python/auto_th11/__main__.py
        python/auto_th11/env.py
        python/auto_th11/projection.py
        python/auto_th11/session.py
        python/auto_th11/types.py
        DESTINATION auto_th11
    )
    install(FILES
        python/auto_th10/__init__.py
        python/auto_th10/env.py
        python/auto_th10/restart.py
        python/auto_th10/session.py
        python/auto_th10/types.py
        DESTINATION auto_th10
    )
endif()

if(AUTO_TH10_BUILD_TOOLS)
    foreach(game IN ITEMS th10 th11 th15)
        add_executable(${game}ctl tools/${game}/${game}ctl.c)
        target_link_libraries(${game}ctl PRIVATE ${game}_core)
        if(MSVC)
            target_compile_options(${game}ctl PRIVATE /W4 /utf-8)
        else()
            target_compile_options(${game}ctl PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endforeach()
endif()

if(AUTO_TH10_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/c)
endif()
