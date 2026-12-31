#include <stdint.h>
#include <string.h>
#include "matrix_test_utils.h"
#include "../../test_oom_wrap.h"

static bool test_create_matrix_null_pointer_arg(void) {
    bool passed = true;
    EXPECT_MAT_STATUS(mat_create(nullptr, 1, 1), MAT_ERR_NULL_ARG);

cleanup:
    return passed;
}

static bool test_create_matrix_not_null_pointer_to_matrix(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 1, 1), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_create(&m, 1, 1), MAT_ERR_NOT_NULL_MATRIX);
    EXPECT_TRUE(m != nullptr);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_create_matrix_zero_dim(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 0, 0), MAT_ERR_INVALID_DIM);
    EXPECT_TRUE(m == nullptr);
    EXPECT_MAT_STATUS(mat_create(&m, 1, 0), MAT_ERR_INVALID_DIM);
    EXPECT_TRUE(m == nullptr);
    EXPECT_MAT_STATUS(mat_create(&m, 0, 1), MAT_ERR_INVALID_DIM);
    EXPECT_TRUE(m == nullptr);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_create_matrix_overflow_dim(void) {
    bool passed = true;
    Matrix *m = nullptr;

    /* 1st ckd_mul: rows * cols */
    EXPECT_MAT_STATUS(mat_create(&m, SIZE_MAX, 2), MAT_ERR_OVERFLOW);
    EXPECT_TRUE(m == nullptr);

    /* 2nd ckd_mul: count * sizeof(double) */
    EXPECT_MAT_STATUS(mat_create(&m, (SIZE_MAX / sizeof(double)) + 1, 1), MAT_ERR_OVERFLOW);
    EXPECT_TRUE(m == nullptr);

    /* ckd_add: sizeof(struct Matrix) + data_bytes */
    EXPECT_MAT_STATUS(mat_create(&m, SIZE_MAX / sizeof(double), 1), MAT_ERR_OVERFLOW);
    EXPECT_TRUE(m == nullptr);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_create_matrix_oom(void) {
    bool passed = true;
    Matrix *m = nullptr;

    test_oom_fail_next_calloc(true);
    EXPECT_MAT_STATUS(mat_create(&m, 1, 1), MAT_ERR_OOM);
    EXPECT_TRUE(m == nullptr);

cleanup:
    test_oom_fail_next_calloc(false);
    mat_free(&m);
    return passed;
}

static bool test_create_matrix(void) {
    bool passed = true;
    Matrix *m = nullptr;
    size_t rows = 0, cols = 0;
    double val = 1.0;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 5), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    EXPECT_MAT_STATUS(mat_rows(&rows, m), MAT_OK);
    EXPECT_TRUE(rows == 3);
    EXPECT_MAT_STATUS(mat_cols(&cols, m), MAT_OK);
    EXPECT_TRUE(cols == 5);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            val = 1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, r, c), MAT_OK);
            EXPECT_NEAR(val, 0.0, 0.0);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_free_matrix_check_null_return(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 2, 2), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    mat_free(&m);
    EXPECT_TRUE(m == nullptr);

cleanup:
    return passed;
}

static bool test_free_matrix_null_and_double_free(void) {
    bool passed = true;
    Matrix *m = nullptr;

    mat_free(nullptr);
    mat_free(&m);
    EXPECT_TRUE(m == nullptr);

    EXPECT_MAT_STATUS(mat_create(&m, 2, 3), MAT_OK);
    EXPECT_TRUE(m != nullptr);
    mat_free(&m);
    EXPECT_TRUE(m == nullptr);
    mat_free(&m);
    EXPECT_TRUE(m == nullptr);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_rows_matrix_null_pointer_arg(void) {
    bool passed = true;
    size_t rows = 10;

    EXPECT_MAT_STATUS(mat_rows(&rows, nullptr), MAT_ERR_NULL_ARG);
    EXPECT_TRUE(rows == 0);

cleanup:
    return passed;
}

static bool test_rows_matrix_null_output_arg(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_rows(nullptr, m), MAT_ERR_NULL_ARG);
    EXPECT_MAT_STATUS(mat_rows(nullptr, nullptr), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_rows_matrix(void) {
    bool passed = true;
    size_t rows = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_rows(&rows, m), MAT_OK);
    EXPECT_TRUE(rows == 3);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_cols_matrix_null_pointer_arg(void) {
    bool passed = true;
    size_t cols = 10;

    EXPECT_MAT_STATUS(mat_cols(&cols, nullptr), MAT_ERR_NULL_ARG);
    EXPECT_TRUE(cols == 0);

cleanup:
    return passed;
}

static bool test_cols_matrix_null_output_arg(void) {
    bool passed = true;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_cols(nullptr, m), MAT_ERR_NULL_ARG);
    EXPECT_MAT_STATUS(mat_cols(nullptr, nullptr), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_cols_matrix(void) {
    bool passed = true;
    size_t cols = 0;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 7), MAT_OK);
    EXPECT_MAT_STATUS(mat_cols(&cols, m), MAT_OK);
    EXPECT_TRUE(cols == 7);

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_mat_same_shape(void) {
    bool passed = true;
    Matrix *m34_a = nullptr, *m34_b = nullptr;
    Matrix *m24 = nullptr, *m35 = nullptr, *m43 = nullptr;
    Matrix *m11_a = nullptr, *m11_b = nullptr, *m14 = nullptr, *m41 = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m34_a, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m34_b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m24, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m35, 3, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m43, 4, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m11_a, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m11_b, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m14, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m41, 4, 1), MAT_OK);

    /* Null arguments */
    EXPECT_TRUE(!mat_same_shape(nullptr, m34_a));
    EXPECT_TRUE(!mat_same_shape(m34_a, nullptr));
    EXPECT_TRUE(!mat_same_shape(nullptr, nullptr));

    /* Identical shapes (same pointer, distinct buffers, degenerate 1x1) */
    EXPECT_TRUE(mat_same_shape(m34_a, m34_a));
    EXPECT_TRUE(mat_same_shape(m34_a, m34_b));
    EXPECT_TRUE(mat_same_shape(m11_a, m11_b));
    EXPECT_TRUE(mat_same_shape(m14, m14));
    EXPECT_TRUE(mat_same_shape(m41, m41));

    /* Different rows, different cols, and transposed (same element count) */
    EXPECT_TRUE(!mat_same_shape(m34_a, m24));
    EXPECT_TRUE(!mat_same_shape(m34_a, m35));
    EXPECT_TRUE(!mat_same_shape(m34_a, m43));
    EXPECT_TRUE(!mat_same_shape(m14, m41));

cleanup:
    mat_free(&m34_a);
    mat_free(&m34_b);
    mat_free(&m24);
    mat_free(&m35);
    mat_free(&m43);
    mat_free(&m11_a);
    mat_free(&m11_b);
    mat_free(&m14);
    mat_free(&m41);
    return passed;
}

static bool test_mat_status_str(void) {
    bool passed = true;
    const MatStatus all_statuses[] = {
        MAT_OK,
        MAT_ERR_NULL_ARG,
        MAT_ERR_INVALID_DIM,
        MAT_ERR_OVERFLOW,
        MAT_ERR_SHAPE_MISMATCH,
        MAT_ERR_ALIASING,
        MAT_ERR_OOM,
        MAT_ERR_OUT_OF_BOUNDS,
        MAT_ERR_INF_OR_NAN,
        MAT_ERR_NOT_NULL_MATRIX,
        MAT_ERR_IO,
    };
    const size_t count = sizeof(all_statuses) / sizeof(all_statuses[0]);

    const char *unknown_neg = mat_status_str((MatStatus)-1);
    const char *unknown_pos = mat_status_str((MatStatus)999);
    EXPECT_TRUE(unknown_neg != nullptr);
    EXPECT_TRUE(unknown_neg[0] != '\0');
    EXPECT_TRUE(unknown_pos != nullptr);
    EXPECT_TRUE(strcmp(unknown_neg, unknown_pos) == 0);

    for (size_t i = 0; i < count; i++) {
        const char *msg = mat_status_str(all_statuses[i]);
        EXPECT_TRUE(msg != nullptr);
        EXPECT_TRUE(msg[0] != '\0');
        EXPECT_TRUE(strcmp(msg, unknown_neg) != 0);

        for (size_t j = i + 1; j < count; j++) {
            const char *other = mat_status_str(all_statuses[j]);
            EXPECT_TRUE(strcmp(msg, other) != 0);
        }
    }

cleanup:
    return passed;
}

void run_matrix_lifecycle_tests(void) {
    RUN_TEST(test_create_matrix_null_pointer_arg);
    RUN_TEST(test_create_matrix_not_null_pointer_to_matrix);
    RUN_TEST(test_create_matrix_zero_dim);
    RUN_TEST(test_create_matrix_overflow_dim);
    RUN_TEST(test_create_matrix_oom);
    RUN_TEST(test_create_matrix);
    RUN_TEST(test_free_matrix_check_null_return);
    RUN_TEST(test_free_matrix_null_and_double_free);
    RUN_TEST(test_rows_matrix_null_pointer_arg);
    RUN_TEST(test_rows_matrix_null_output_arg);
    RUN_TEST(test_rows_matrix);
    RUN_TEST(test_cols_matrix_null_pointer_arg);
    RUN_TEST(test_cols_matrix_null_output_arg);
    RUN_TEST(test_cols_matrix);
    RUN_TEST(test_mat_same_shape);
    RUN_TEST(test_mat_status_str);
}
