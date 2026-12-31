#ifndef AUTO_TH_TEST_H
#define AUTO_TH_TEST_H

#include <stdbool.h>
#include <stdio.h>

typedef struct {
    unsigned int cases;
    unsigned int checks;
    unsigned int failures;
    const char *name;
} test_context;

/* Explicit per-run state keeps fixtures and nested test runs independent.
 * Checks remain active under NDEBUG; expressions are evaluated exactly once. */
static inline bool test_check(test_context *test, bool passed, const char *expression, const char *file, int line) {
    test->checks++;
    if (!passed) {
        test->failures++;
        fprintf(stderr, "%s:%d: %s: %s\n", file, line, test->name ? test->name : "setup", expression);
    }
    return passed;
}

static inline void test_run(test_context *test, void (*function)(test_context *), const char *name) {
    const char *previous = test->name;
    const unsigned int failures = test->failures;
    test->name = name;
    test->cases++;
    function(test);
    fprintf(stdout, "%s %s\n", test->failures == failures ? "PASS" : "FAIL", name);
    test->name = previous;
}

static inline int test_result(const test_context *test) {
    fprintf(stdout, "%u cases, %u checks, %u failures\n", test->cases, test->checks, test->failures);
    return test->failures ? 1 : 0;
}

/* CHECK and REQUIRE expect a local test_context pointer named test.
 * REQUIRE only returns from the current function: put owned-resource cleanup
 * in its caller, or release resources explicitly before returning instead. */
#define CHECK(expression) ((void)test_check(test, !!(expression), #expression, __FILE__, __LINE__))
#define REQUIRE(expression) \
    do { \
        if (!test_check(test, !!(expression), #expression, __FILE__, __LINE__)) \
            return; \
    } while (0)
#define RUN_TEST(context, function) test_run((context), (function), #function)

#endif
