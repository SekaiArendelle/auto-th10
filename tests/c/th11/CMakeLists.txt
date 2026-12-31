add_game_test(th11 api core)
add_game_test(th11 snapshot internal)
add_game_test(th11 input internal user32 advapi32)
add_game_test(th11 keyboard internal)

if(AUTO_TH10_BUILD_PYTHON)
    add_game_test(th11 mapping binding)
endif()

if(AUTO_TH10_BUILD_TOOLS)
    add_game_test(th11 cli cli)
    add_test(NAME th11_cli_help COMMAND th11ctl --help)
    set_tests_properties(th11_cli_help PROPERTIES LABELS "th11;cli" PASS_REGULAR_EXPRESSION "hold STEPS")
endif()
