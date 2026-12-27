#include "matrix_test_utils.h"

static bool test_mat_print(void) {
    bool passed = true;
    Matrix *m = nullptr, *rect = nullptr;

    EXPECT_MAT_STATUS(mat_print(nullptr), MAT_ERR_NULL_ARG);

    EXPECT_MAT_STATUS(mat_create(&m, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(1.25, m, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-3.5, m, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_print(m), MAT_OK);

    /* Rectangular matrix with off-diagonal values exercises row/col bounds under ASan */
    EXPECT_MAT_STATUS(mat_create(&rect, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(4.5, rect, 0, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-2.25, rect, 1, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_print(rect), MAT_OK);

cleanup:
    mat_free(&m);
    mat_free(&rect);
    return passed;
}

void run_matrix_print_tests(void) {
    RUN_TEST(test_mat_print);
}
