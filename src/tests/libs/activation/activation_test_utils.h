#ifndef ACTIVATION_TEST_UTILS_H
#define ACTIVATION_TEST_UTILS_H

#include <math.h>
#include "../../../libs/activation.h"
#include "../../test_harness.h"

#define EXPECT_ACT_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), act_status_str)

#define EXPECT_MAT_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), mat_status_str)

static inline double fp_tol(double ref_scale) {
    return 1e-12 * fmax(1.0, ref_scale);
}

void run_activation_api_tests(void);
void run_activation_math_tests(void);

#endif
