add_game_test(th10 api core)
add_game_test(th10 resources internal)

if(AUTO_TH10_BUILD_PYTHON)
    add_game_test(th10 mapping binding)
endif()

if(AUTO_TH10_BUILD_TOOLS)
    # This executable is a fake-backed CLI, exercised as separate processes by
    # the script so command errors and exact output remain observable.
    add_executable(test_th10_cli test_cli.c)
    target_compile_features(test_th10_cli PRIVATE c_std_17)
    target_include_directories(test_th10_cli PRIVATE "${PROJECT_SOURCE_DIR}/tests/c/support")
    target_link_libraries(test_th10_cli PRIVATE th10_core)
    add_test(NAME th10_cli_session COMMAND "${CMAKE_COMMAND}"
        "-DCLI=$<TARGET_FILE:test_th10_cli>" -P "${CMAKE_CURRENT_SOURCE_DIR}/cli_session.cmake")
    add_test(NAME th10_cli_default_backend_selection COMMAND th10ctl --help)
    set_tests_properties(th10_cli_default_backend_selection PROPERTIES
        PASS_REGULAR_EXPRESSION "Selected input backend: background")
    add_test(NAME th10_cli_foreground_backend_selection COMMAND th10ctl --input-backend foreground --help)
    set_tests_properties(th10_cli_foreground_backend_selection PROPERTIES
        PASS_REGULAR_EXPRESSION "Selected input backend: foreground")
    add_test(NAME th10_cli_invalid_input_backend COMMAND th10ctl --input-backend invalid hold left 1)
    set_tests_properties(th10_cli_invalid_input_backend PROPERTIES WILL_FAIL TRUE)
    set_tests_properties(th10_cli_session th10_cli_default_backend_selection
        th10_cli_foreground_backend_selection th10_cli_invalid_input_backend
        PROPERTIES LABELS "th10;cli")
endif()
