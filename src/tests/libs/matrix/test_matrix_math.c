#include "math/math_test_utils.h"

void run_matrix_math_tests(void) {
    run_matrix_add_tests();
    run_matrix_sub_tests();
    run_matrix_add_scalar_tests();
    run_matrix_mul_scalar_tests();
    run_matrix_mul_tests();
    run_matrix_transpose_tests();
    run_matrix_hadamard_tests();
    run_matrix_add_row_vec_tests();
    run_matrix_apply_tests();
    run_matrix_sum_rows_tests();
}
