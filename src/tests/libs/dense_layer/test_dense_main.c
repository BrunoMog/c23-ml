#include "dense_test_utils.h"

int main(void) {
    test_reset_counters();

    run_dense_lifecycle_tests();
    run_dense_access_tests();
    run_dense_forward_tests();

    test_print_summary();
    return tests_failed == 0 ? 0 : 1;
}
