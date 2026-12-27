#ifndef TEST_HARNESS_H
#define TEST_HARNESS_H

#include <math.h>
#include <stdio.h>

extern int tests_run;
extern int tests_failed;

void test_reset_counters(void);
void test_print_summary(void);

#define EXPECT_TRUE(cond) do {                                             \
    if (!(cond)) {                                                         \
        fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        passed = false;                                                    \
        goto cleanup;                                                      \
    }                                                                      \
} while (0)

#define EXPECT_STATUS_STR(expr, expected, to_str_fn) do {                  \
    typeof(expr) _s = (expr);                                              \
    typeof(expected) _e = (expected);                                      \
    if (_s != _e) {                                                        \
        fprintf(stderr, "  FAIL %s:%d: got %s, expected %s\n",             \
                __FILE__, __LINE__, (to_str_fn)(_s), (to_str_fn)(_e));     \
        passed = false;                                                    \
        goto cleanup;                                                      \
    }                                                                      \
} while (0)

#define EXPECT_NEAR(actual, expected, tol) do {                            \
    double _a = (actual), _e = (expected);                                 \
    if (!(fabs(_a - _e) <= (tol))) {                                       \
        fprintf(stderr, "  FAIL %s:%d: got %.12g, expected %.12g\n",       \
                __FILE__, __LINE__, _a, _e);                               \
        passed = false;                                                    \
        goto cleanup;                                                      \
    }                                                                      \
} while (0)

#define RUN_TEST(fn) do {                                                  \
    tests_run++;                                                           \
    if (fn()) {                                                            \
        printf("[PASS] %s\n", #fn);                                        \
    } else {                                                               \
        tests_failed++;                                                    \
        printf("[FAIL] %s\n", #fn);                                        \
    }                                                                      \
} while (0)

#endif
