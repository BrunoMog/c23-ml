#ifndef DENSE_TEST_UTILS_H
#define DENSE_TEST_UTILS_H

#include <math.h>
#include "../../../libs/dense_layer.h"
#include "../../test_harness.h"

#define EXPECT_DENSE_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), dense_status_str)

#define EXPECT_MAT_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), mat_status_str)

#define EXPECT_ACT_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), act_status_str)

#define EXPECT_RNG_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), rng_status_str)

static inline double fp_tol(double ref_scale) {
    return 1e-12 * fmax(1.0, ref_scale);
}

void run_dense_lifecycle_tests(void);
void run_dense_access_tests(void);
void run_dense_forward_tests(void);

#endif
