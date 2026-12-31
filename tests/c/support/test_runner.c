#include "test.h"

static void expected_failures(test_context *test) {
    int evaluations = 0;
    CHECK(++evaluations == 1);
    CHECK(false);
    CHECK(evaluations == 1);
    REQUIRE(++evaluations == 2);
    CHECK(evaluations == 2);
    REQUIRE(false);
    CHECK(false);
}

static void following_case(test_context *test) {
    CHECK(true);
}

static void test_runner_contract(test_context *test) {
    test_context nested = {0};
    RUN_TEST(&nested, expected_failures);
    RUN_TEST(&nested, following_case);
    CHECK(nested.cases == 2);
    CHECK(nested.checks == 7);
    CHECK(nested.failures == 2);
    CHECK(nested.name == NULL);
    CHECK(test_result(&nested) == 1);
}

int main(void) {
    test_context context = {0};
    RUN_TEST(&context, test_runner_contract);
    return test_result(&context);
}
