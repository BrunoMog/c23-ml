#include "matrix_test_utils.h"

int main(void) {
    test_reset_counters();

    run_matrix_lifecycle_tests();
    run_matrix_access_tests();
    run_matrix_math_tests();
    run_matrix_print_tests();

    test_print_summary();
    return tests_failed == 0 ? 0 : 1;
}
