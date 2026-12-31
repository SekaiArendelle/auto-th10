# White-box tests compile the included implementation themselves; only public
# API, CLI and binding tests link the corresponding game library.
function(add_game_test game name kind)
    set(target test_${game}_${name})
    add_executable(${target} test_${name}.c)
    target_compile_features(${target} PRIVATE c_std_17)
    target_include_directories(${target} PRIVATE
        "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/tests/c/support")
    if(NOT kind STREQUAL "internal")
        target_link_libraries(${target} PRIVATE ${game}_core)
    endif()
    target_link_libraries(${target} PRIVATE ${ARGN})
    if(kind STREQUAL "binding")
        # Static mapping helpers require including the binding and starting an
        # interpreter. Pixi puts pythonXYY.dll on PATH when running CTest.
        target_link_libraries(${target} PRIVATE Python3::Module)
        if(MSVC)
            set_property(TARGET ${target} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
            target_compile_options(${target} PRIVATE /U_DEBUG)
        endif()
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
        # CPython slot tables intentionally store function pointers as void *.
        if(NOT kind STREQUAL "binding")
            target_compile_options(${target} PRIVATE -Wpedantic)
        endif()
    endif()
    add_test(NAME ${game}_${name} COMMAND ${target})
    set_tests_properties(${game}_${name} PROPERTIES LABELS "${game};${kind}")
endfunction()

add_executable(test_runner support/test_runner.c)
target_compile_features(test_runner PRIVATE c_std_17)
# Exercise the assertion contract even in a Debug build with NDEBUG defined.
target_compile_definitions(test_runner PRIVATE NDEBUG)
add_test(NAME test_runner COMMAND test_runner)
set_tests_properties(test_runner PROPERTIES LABELS "support")

add_subdirectory(th10)
add_subdirectory(th11)
add_subdirectory(th15)
