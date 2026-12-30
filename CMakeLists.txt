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
    add_executable(test_c_api tests/c/test_c_api.c)
    target_link_libraries(test_c_api PRIVATE th10_core)
    add_test(NAME c_api COMMAND test_c_api)
    add_executable(test_resources tests/c/test_resources.c)
    target_compile_features(test_resources PRIVATE c_std_17)
    target_include_directories(test_resources PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME resources COMMAND test_resources)
    foreach(test IN ITEMS api snapshot input)
        add_executable(test_th15_${test} tests/c/test_th15_${test}.c)
        target_link_libraries(test_th15_${test} PRIVATE th15_core)
        add_test(NAME th15_${test} COMMAND test_th15_${test})
    endforeach()
    if(AUTO_TH10_BUILD_TOOLS)
        add_executable(test_th15_cli tests/c/test_th15_cli.c)
        target_link_libraries(test_th15_cli PRIVATE th15_core)
        add_test(NAME th15_cli COMMAND test_th15_cli)
        add_test(NAME th15_cli_help COMMAND th15ctl --help)
    endif()
    add_executable(test_th11_keyboard tests/c/test_th11_keyboard.c)
    target_compile_features(test_th11_keyboard PRIVATE c_std_17)
    add_test(NAME th11_keyboard COMMAND test_th11_keyboard)
    add_executable(test_th11_snapshot tests/c/test_th11_snapshot.c)
    target_compile_features(test_th11_snapshot PRIVATE c_std_17)
    target_include_directories(test_th11_snapshot PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME th11_snapshot COMMAND test_th11_snapshot)
    add_executable(test_th11_api tests/c/test_th11_api.c)
    target_link_libraries(test_th11_api PRIVATE th11_core)
    add_test(NAME th11_api COMMAND test_th11_api)
    add_executable(test_th11_input tests/c/test_th11_input.c)
    target_compile_features(test_th11_input PRIVATE c_std_17)
    target_include_directories(test_th11_input PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_th11_input PRIVATE user32 advapi32)
    add_test(NAME th11_input COMMAND test_th11_input)
    if(AUTO_TH10_BUILD_TOOLS)
        add_test(NAME th11_cli_help COMMAND th11ctl --help)
        set_tests_properties(th11_cli_help PROPERTIES PASS_REGULAR_EXPRESSION "hold STEPS")
        add_executable(test_th11_cli tests/c/test_th11_cli.c)
        target_link_libraries(test_th11_cli PRIVATE th11_core)
        add_test(NAME th11_cli COMMAND test_th11_cli)
        add_executable(test_cli_session tests/c/test_cli_session.c)
        target_link_libraries(test_cli_session PRIVATE th10_core)
        add_test(NAME cli_session COMMAND "${CMAKE_COMMAND}"
            "-DCLI=$<TARGET_FILE:test_cli_session>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/c/cli_session.cmake"
        )
        add_test(NAME cli_default_backend_selection COMMAND th10ctl --help)
        set_tests_properties(cli_default_backend_selection PROPERTIES
            PASS_REGULAR_EXPRESSION "Selected input backend: background"
        )
        add_test(NAME cli_foreground_backend_selection
            COMMAND th10ctl --input-backend foreground --help
        )
        set_tests_properties(cli_foreground_backend_selection PROPERTIES
            PASS_REGULAR_EXPRESSION "Selected input backend: foreground"
        )
        add_test(NAME cli_invalid_input_backend
            COMMAND th10ctl --input-backend invalid hold left 1
        )
        set_tests_properties(cli_invalid_input_backend PROPERTIES WILL_FAIL TRUE)
    endif()
    if(AUTO_TH10_BUILD_PYTHON)
        # The tag -> exception mapping lives in static functions of the binding,
        # so this test includes the binding and starts an interpreter instead of
        # loading the module it cannot call into. It needs pythonXYY.dll on PATH,
        # which the pixi tasks provide when they run ctest.
        add_executable(test_native_mapping tests/c/test_native_mapping.c)
        target_link_libraries(test_native_mapping PRIVATE th10_core Python3::Module)
        target_include_directories(test_native_mapping
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        if(MSVC)
            set_property(TARGET test_native_mapping PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
            target_compile_options(test_native_mapping PRIVATE /U_DEBUG)
        else()
            # -Wpedantic is left out because the binding's PyType_Slot tables are
            # not written for it (ISO C forbids a function pointer in a void *
            # slot), and the extension itself is not built with it either.
            target_compile_options(test_native_mapping PRIVATE -Wall -Wextra)
        endif()
        add_test(NAME native_mapping COMMAND test_native_mapping)

        add_executable(test_th11_mapping tests/c/test_th11_mapping.c)
        target_link_libraries(test_th11_mapping PRIVATE th11_core Python3::Module)
        if(MSVC)
            set_property(TARGET test_th11_mapping PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
            target_compile_options(test_th11_mapping PRIVATE /U_DEBUG)
        endif()
        add_test(NAME th11_mapping COMMAND test_th11_mapping)

        add_executable(test_th15_mapping tests/c/test_th15_mapping.c)
        target_link_libraries(test_th15_mapping PRIVATE th15_core Python3::Module)
        if(MSVC)
            set_property(TARGET test_th15_mapping PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
            target_compile_options(test_th15_mapping PRIVATE /U_DEBUG)
        endif()
        add_test(NAME th15_mapping COMMAND test_th15_mapping)
    endif()
endif()
