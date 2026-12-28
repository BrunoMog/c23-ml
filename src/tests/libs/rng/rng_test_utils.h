#ifndef RNG_TEST_UTILS_H
#define RNG_TEST_UTILS_H

#include "../../../libs/rng.h"
#include "../../test_harness.h"

#define EXPECT_RNG_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), rng_status_str)

void run_rng_lifecycle_tests(void);
void run_rng_sampling_tests(void);
void run_rng_fill_tests(void);

#endif
