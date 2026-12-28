#ifndef MATRIX_MATH_TEST_UTILS_H
#define MATRIX_MATH_TEST_UTILS_H

#include <math.h>
#include "../matrix_test_utils.h"

/* Combined absolute/relative tolerance for IEEE 754 double arithmetic. */
static inline double fp_tol(double ref_scale) {
    return 1e-12 * fmax(1.0, ref_scale);
}

void run_matrix_add_tests(void);
void run_matrix_sub_tests(void);
void run_matrix_add_scalar_tests(void);
void run_matrix_mul_scalar_tests(void);
void run_matrix_mul_tests(void);
void run_matrix_transpose_tests(void);
void run_matrix_hadamard_tests(void);
void run_matrix_add_row_vec_tests(void);
void run_matrix_apply_tests(void);
void run_matrix_sum_rows_tests(void);

#endif
