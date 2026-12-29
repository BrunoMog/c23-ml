#include "activation_test_utils.h"

int main(void) {
    test_reset_counters();

    run_activation_api_tests();
    run_activation_math_tests();

    test_print_summary();
    return tests_failed == 0 ? 0 : 1;
}
