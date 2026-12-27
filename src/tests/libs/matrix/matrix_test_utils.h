#ifndef MATRIX_TEST_UTILS_H
#define MATRIX_TEST_UTILS_H

#include "../../../libs/matrix.h"
#include "../../test_harness.h"

#define EXPECT_MAT_STATUS(expr, expected) \
    EXPECT_STATUS_STR((expr), (expected), mat_status_str)

void run_matrix_lifecycle_tests(void);
void run_matrix_access_tests(void);
void run_matrix_math_tests(void);
void run_matrix_print_tests(void);

#endif
