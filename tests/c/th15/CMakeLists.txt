add_game_test(th15 api core)
add_game_test(th15 snapshot internal)
add_game_test(th15 input internal user32 advapi32)

if(AUTO_TH10_BUILD_PYTHON)
    add_game_test(th15 mapping binding)
endif()

if(AUTO_TH10_BUILD_TOOLS)
    add_game_test(th15 cli cli)
    add_test(NAME th15_cli_help COMMAND th15ctl --help)
    set_tests_properties(th15_cli_help PROPERTIES LABELS "th15;cli")
endif()
