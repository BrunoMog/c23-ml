#include "test_harness.h"

int tests_run = 0;
int tests_failed = 0;

void test_reset_counters(void) {
    tests_run = 0;
    tests_failed = 0;
}

void test_print_summary(void) {
    printf("\nSummary: %d run, %d passed, %d failed\n",
           tests_run, tests_run - tests_failed, tests_failed);
}
