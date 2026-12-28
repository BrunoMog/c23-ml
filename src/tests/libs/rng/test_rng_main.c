#include "rng_test_utils.h"

int main(void) {
    test_reset_counters();

    run_rng_lifecycle_tests();
    run_rng_sampling_tests();
    run_rng_fill_tests();

    test_print_summary();
    return tests_failed == 0 ? 0 : 1;
}
