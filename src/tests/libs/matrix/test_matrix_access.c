#include <math.h>
#include "matrix_test_utils.h"

static bool test_get_matrix_null_pointer_to_matrix(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 0, col = 0;

    EXPECT_MAT_STATUS(mat_get(&val, nullptr, row, col), MAT_ERR_NULL_ARG);
    EXPECT_TRUE(val == 0.0);

cleanup:
    return passed;
}

static bool test_get_matrix_null_pointer_to_val(void) {
    bool passed = true;
    size_t row = 0, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_get(nullptr, m, row, col), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_get_matrix_row_out_of_bounds(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 10, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_ERR_OUT_OF_BOUNDS);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_get_matrix_col_out_of_bounds(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 0, col = 9;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_ERR_OUT_OF_BOUNDS);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_get_matrix(void) {
    bool passed = true;
    double val = 0.0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);

    EXPECT_MAT_STATUS(mat_set(2.0, m, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(3.5, m, 2, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-4.25, m, 9, 8), MAT_OK);

    EXPECT_MAT_STATUS(mat_get(&val, m, 0, 0), MAT_OK);
    EXPECT_TRUE(val == 2.0);
    EXPECT_MAT_STATUS(mat_get(&val, m, 2, 7), MAT_OK);
    EXPECT_TRUE(val == 3.5);
    EXPECT_MAT_STATUS(mat_get(&val, m, 9, 8), MAT_OK);
    EXPECT_TRUE(val == -4.25);

    /* Ensure neighboring positions remain untouched */
    val = 1.0;
    EXPECT_MAT_STATUS(mat_get(&val, m, 7, 2), MAT_OK);
    EXPECT_TRUE(val == 0.0);
    val = 1.0;
    EXPECT_MAT_STATUS(mat_get(&val, m, 3, 0), MAT_OK);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix_null_pointer_to_matrix(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 0, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_set(val, nullptr, row, col), MAT_ERR_NULL_ARG);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix_row_out_of_bounds(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 10, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_set(val, m, row, col), MAT_ERR_OUT_OF_BOUNDS);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix_col_out_of_bounds(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 0, col = 9;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_set(val, m, row, col), MAT_ERR_OUT_OF_BOUNDS);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix_nan_val(void) {
    bool passed = true;
    double val = nan("");
    size_t row = 0, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_set(val, m, row, col), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix_inf_val(void) {
    bool passed = true;
    double val = 1.0;
    size_t row = 0, col = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);

    EXPECT_MAT_STATUS(mat_set(INFINITY, m, row, col), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
    EXPECT_TRUE(val == 0.0);

    val = 1.0;
    EXPECT_MAT_STATUS(mat_set(-INFINITY, m, row, col), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_set_matrix(void) {
    bool passed = true;
    double val = 0.0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);

    EXPECT_MAT_STATUS(mat_set(1.5, m, 2, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-6.0, m, 9, 8), MAT_OK);

    EXPECT_MAT_STATUS(mat_get(&val, m, 2, 7), MAT_OK);
    EXPECT_TRUE(val == 1.5);
    EXPECT_MAT_STATUS(mat_get(&val, m, 9, 8), MAT_OK);
    EXPECT_TRUE(val == -6.0);

    val = 1.0;
    EXPECT_MAT_STATUS(mat_get(&val, m, 0, 0), MAT_OK);
    EXPECT_TRUE(val == 0.0);
    val = 1.0;
    EXPECT_MAT_STATUS(mat_get(&val, m, 7, 2), MAT_OK);
    EXPECT_TRUE(val == 0.0);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_fill_matrix_null_pointer_to_matrix(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_fill(1.0, nullptr), MAT_ERR_NULL_ARG);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_fill_matrix_nan_val(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_fill(nan(""), m), MAT_ERR_INF_OR_NAN);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_fill_matrix_inf_val(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_fill(INFINITY, m), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_fill(-INFINITY, m), MAT_ERR_INF_OR_NAN);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_fill_matrix(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 10, 9), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_fill(1.0, m), MAT_OK);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, row, col), MAT_OK);
            EXPECT_TRUE(val == 1.0);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_copy_matrix_null_pointer_to_input_matrix(void) {
    bool passed = true;
    Matrix *m2 = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m2, 10, 9), MAT_OK);
    EXPECT_TRUE(m2 != nullptr);
    EXPECT_MAT_STATUS(mat_copy(m2, nullptr), MAT_ERR_NULL_ARG);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m2, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

cleanup:
    mat_free(&m2);
    return passed;
}

static bool test_copy_matrix_null_pointer_to_out_matrix(void) {
    bool passed = true;
    double expected_val = 2.0;
    Matrix *m1 = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m1, 10, 9), MAT_OK);
    EXPECT_TRUE(m1 != nullptr);
    EXPECT_MAT_STATUS(mat_fill(expected_val, m1), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(nullptr, m1), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&m1);
    return passed;
}

static bool test_copy_matrix_out_equals_input(void) {
    bool passed = true;
    double expected_val = 2.0;
    Matrix *m1 = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m1, 10, 9), MAT_OK);
    EXPECT_TRUE(m1 != nullptr);
    EXPECT_MAT_STATUS(mat_fill(expected_val, m1), MAT_OK);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wrestrict"
#endif
    EXPECT_MAT_STATUS(mat_copy(m1, m1), MAT_ERR_ALIASING);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, m1, row, col), MAT_OK);
            EXPECT_TRUE(val == expected_val);
        }
    }

cleanup:
    mat_free(&m1);
    return passed;
}

static bool test_copy_matrix_shape_mismatch(void) {
    bool passed = true;
    double expected_val = 2.0;
    Matrix *m1 = nullptr, *m_bad_cols = nullptr, *m_bad_rows = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m1, 10, 9), MAT_OK);
    EXPECT_TRUE(m1 != nullptr);
    EXPECT_MAT_STATUS(mat_fill(expected_val, m1), MAT_OK);

    /* Column mismatch: 10x9 vs 10x10 */
    EXPECT_MAT_STATUS(mat_create(&m_bad_cols, 10, 10), MAT_OK);
    EXPECT_TRUE(m_bad_cols != nullptr);
    EXPECT_MAT_STATUS(mat_copy(m_bad_cols, m1), MAT_ERR_SHAPE_MISMATCH);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 10; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m_bad_cols, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

    /* Row mismatch: 10x9 vs 11x9 */
    EXPECT_MAT_STATUS(mat_create(&m_bad_rows, 11, 9), MAT_OK);
    EXPECT_TRUE(m_bad_rows != nullptr);
    EXPECT_MAT_STATUS(mat_copy(m_bad_rows, m1), MAT_ERR_SHAPE_MISMATCH);
    for (size_t row = 0; row < 11; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m_bad_rows, row, col), MAT_OK);
            EXPECT_TRUE(val == 0.0);
        }
    }

cleanup:
    mat_free(&m1);
    mat_free(&m_bad_cols);
    mat_free(&m_bad_rows);
    return passed;
}

static bool test_copy_matrix(void) {
    bool passed = true;
    Matrix *m1 = nullptr, *m2 = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m1, 10, 9), MAT_OK);
    EXPECT_TRUE(m1 != nullptr);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double val = (double)(row * 100 + col);
            EXPECT_MAT_STATUS(mat_set(val, m1, row, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_create(&m2, 10, 9), MAT_OK);
    EXPECT_TRUE(m2 != nullptr);
    /* Pre-populate destination to ensure mat_copy overwrites dirty buffers */
    EXPECT_MAT_STATUS(mat_fill(-77.0, m2), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(m2, m1), MAT_OK);
    for (size_t row = 0; row < 10; row++) {
        for (size_t col = 0; col < 9; col++) {
            double expected = (double)(row * 100 + col);
            double val = -1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m2, row, col), MAT_OK);
            EXPECT_TRUE(val == expected);
        }
    }

    /* Modifying the copy must not affect the source */
    EXPECT_MAT_STATUS(mat_set(-999.0, m2, 2, 7), MAT_OK);
    double src_val = 0.0;
    EXPECT_MAT_STATUS(mat_get(&src_val, m1, 2, 7), MAT_OK);
    EXPECT_TRUE(src_val == 207.0);

cleanup:
    mat_free(&m1);
    mat_free(&m2);
    return passed;
}

static bool test_from_array_null_out(void) {
    bool passed = true;
    const double src[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };

    EXPECT_MAT_STATUS(mat_from_array(nullptr, src, 6), MAT_ERR_NULL_ARG);

cleanup:
    return passed;
}

static bool test_from_array_null_src(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = 7.5;
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(out, nullptr, rows * cols), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    return passed;
}

static bool test_from_array_shape_mismatch(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = 42.0;
    const double src[8] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    /* len smaller than rows * cols (including 0) */
    EXPECT_MAT_STATUS(mat_from_array(out, src, 0), MAT_ERR_SHAPE_MISMATCH);
    EXPECT_MAT_STATUS(mat_from_array(out, src, rows * cols - 1), MAT_ERR_SHAPE_MISMATCH);
    /* len larger than rows * cols */
    EXPECT_MAT_STATUS(mat_from_array(out, src, rows * cols + 1), MAT_ERR_SHAPE_MISMATCH);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    return passed;
}

static bool test_from_array_nan_val(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = -5.5;
    const double src_mid[6] = { 1.0, 2.0, nan(""), 4.0, 5.0, 6.0 };
    const double src_last[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, nan("") };
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(out, src_mid, rows * cols), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_from_array(out, src_last, rows * cols), MAT_ERR_INF_OR_NAN);
    /* Ensure out was not partially written before detecting NaN (including last element) */
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    return passed;
}

static bool test_from_array_inf_val(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = 9.25;
    const double src_pos_inf[6] = { 1.0, 2.0, INFINITY, 4.0, 5.0, 6.0 };
    const double src_neg_inf[6] = { 1.0, 2.0, 3.0, -INFINITY, 5.0, 6.0 };
    const double src_last_inf[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, -INFINITY };
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(out, src_pos_inf, rows * cols), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_from_array(out, src_neg_inf, rows * cols), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_from_array(out, src_last_inf, rows * cols), MAT_ERR_INF_OR_NAN);
    /* Ensure out was not partially written before detecting +/-Inf (including last element) */
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    return passed;
}

static bool test_from_array_valid(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    double src[12] = {
         1.5, -2.25,  0.0,   3.75,
        -4.0,  5.5,  -6.125, 7.0,
         0.1, -0.2,   0.3,  -0.4,
    };
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    /* Pre-populate to ensure mat_from_array overwrites dirty buffers */
    EXPECT_MAT_STATUS(mat_fill(-77.0, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(out, src, rows * cols), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == src[r * cols + c]);
        }
    }

    /* Modifying src afterwards must not affect the matrix */
    src[0] = -999.0;
    double first_val = 0.0;
    EXPECT_MAT_STATUS(mat_get(&first_val, out, 0, 0), MAT_OK);
    EXPECT_TRUE(first_val == 1.5);

cleanup:
    mat_free(&out);
    return passed;
}

static bool test_from_array_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    const double src[4] = { -1.25, 0.0, 2.5, 3.75 };
    Matrix *out = nullptr;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];
        EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(99.0, out), MAT_OK);

        EXPECT_MAT_STATUS(mat_from_array(out, src, rows * cols), MAT_OK);
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double val = 0.0;
                EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
                EXPECT_TRUE(val == src[r * cols + c]);
            }
        }
        mat_free(&out);
    }

cleanup:
    mat_free(&out);
    return passed;
}

void run_matrix_access_tests(void) {
    RUN_TEST(test_get_matrix_null_pointer_to_matrix);
    RUN_TEST(test_get_matrix_null_pointer_to_val);
    RUN_TEST(test_get_matrix_row_out_of_bounds);
    RUN_TEST(test_get_matrix_col_out_of_bounds);
    RUN_TEST(test_get_matrix);
    RUN_TEST(test_set_matrix_null_pointer_to_matrix);
    RUN_TEST(test_set_matrix_row_out_of_bounds);
    RUN_TEST(test_set_matrix_col_out_of_bounds);
    RUN_TEST(test_set_matrix_nan_val);
    RUN_TEST(test_set_matrix_inf_val);
    RUN_TEST(test_set_matrix);
    RUN_TEST(test_fill_matrix_null_pointer_to_matrix);
    RUN_TEST(test_fill_matrix_nan_val);
    RUN_TEST(test_fill_matrix_inf_val);
    RUN_TEST(test_fill_matrix);
    RUN_TEST(test_copy_matrix_null_pointer_to_input_matrix);
    RUN_TEST(test_copy_matrix_null_pointer_to_out_matrix);
    RUN_TEST(test_copy_matrix_out_equals_input);
    RUN_TEST(test_copy_matrix_shape_mismatch);
    RUN_TEST(test_copy_matrix);
    RUN_TEST(test_from_array_null_out);
    RUN_TEST(test_from_array_null_src);
    RUN_TEST(test_from_array_shape_mismatch);
    RUN_TEST(test_from_array_nan_val);
    RUN_TEST(test_from_array_inf_val);
    RUN_TEST(test_from_array_valid);
    RUN_TEST(test_from_array_degenerate_shapes);
}
