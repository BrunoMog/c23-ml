#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_sum_rows_null_out(void) {
    bool passed = true;
    Matrix *in = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, in), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(nullptr, in), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&in);
    return passed;
}

static bool test_sum_rows_null_in(void) {
    bool passed = true;
    const size_t cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(out, nullptr), MAT_ERR_NULL_ARG);
    for (size_t c = 0; c < cols; c++) {
        double val = 0.0;
        EXPECT_MAT_STATUS(mat_get(&val, out, 0, c), MAT_OK);
        EXPECT_TRUE(val == sentinel);
    }

cleanup:
    mat_free(&out);
    return passed;
}

/* ---------- 2. Shape mismatch tests ---------- */

static bool test_sum_rows_shape_mismatch_cols(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *in = nullptr, *out = nullptr;

    /* in is 3x4, out is 1x5 (column count mismatch) */
    EXPECT_MAT_STATUS(mat_create(&in, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 1, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, in), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(out, in), MAT_ERR_SHAPE_MISMATCH);
    for (size_t c = 0; c < 5; c++) {
        double val = 0.0;
        EXPECT_MAT_STATUS(mat_get(&val, out, 0, c), MAT_OK);
        EXPECT_TRUE(val == sentinel);
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    return passed;
}

static bool test_sum_rows_shape_mismatch_out_rows(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *in = nullptr, *out = nullptr;

    /* in is 3x4, out is 2x4 (out->rows > 1) */
    EXPECT_MAT_STATUS(mat_create(&in, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, in), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(out, in), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    return passed;
}

/* ---------- 3. Valid cases ---------- */

static bool test_sum_rows_valid_multi_row(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double in_vals[12] = {
         1.0, -2.5,  0.1,  3.25,
        -4.0,  5.0,  0.2, -3.25,
         2.5, -1.25, 0.3,  0.5,
    };
    const double expected[4] = { -0.5, 1.25, 0.6, 0.5 };
    Matrix *in = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 1, cols), MAT_OK);
    /* Pre-populate out to ensure mat_sum_rows overwrites dirty buffers */
    EXPECT_MAT_STATUS(mat_fill(99.0, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(in, in_vals, rows * cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(out, in), MAT_OK);

    for (size_t c = 0; c < cols; c++) {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, out, 0, c), MAT_OK);
        EXPECT_NEAR(got, expected[c], fp_tol(10.0));
    }

    /* Input must remain unchanged */
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double got_in = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got_in, in, r, c), MAT_OK);
            EXPECT_TRUE(got_in == in_vals[r * cols + c]);
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    return passed;
}

static bool test_sum_rows_valid_single_row(void) {
    bool passed = true;
    const size_t cols = 4;
    const double in_vals[4] = { -1.5, 0.0, 2.25, 1.0 / 3.0 };
    Matrix *in = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-50.0, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(in, in_vals, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_sum_rows(out, in), MAT_OK);

    for (size_t c = 0; c < cols; c++) {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, out, 0, c), MAT_OK);
        EXPECT_NEAR(got, in_vals[c], fp_tol(fabs(in_vals[c])));
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    return passed;
}

static bool test_sum_rows_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    Matrix *in = nullptr, *out = nullptr;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];

        EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&out, 1, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vin = ((double)(r * cols + c) - 1.5) * 0.25;
                EXPECT_MAT_STATUS(mat_set(vin, in, r, c), MAT_OK);
            }
        }

        EXPECT_MAT_STATUS(mat_sum_rows(out, in), MAT_OK);

        for (size_t c = 0; c < cols; c++) {
            double expected = 0.0;
            double scale = 0.0;
            for (size_t r = 0; r < rows; r++) {
                double vin = ((double)(r * cols + c) - 1.5) * 0.25;
                expected += vin;
                scale += fabs(vin);
            }
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, out, 0, c), MAT_OK);
            EXPECT_NEAR(got, expected, fp_tol(scale));
        }

        mat_free(&in);
        mat_free(&out);
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    return passed;
}

/* ---------- 4. Algebraic properties ---------- */

static bool test_sum_rows_property_linearity_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double a_vals[12] = {
         1.2, -2.3,  0.5,  3.1,
        -0.4,  4.5, -1.5,  2.2,
         0.8, -1.1,  2.7, -3.3,
    };
    const double b_vals[12] = {
        -0.7,  1.4,  2.5, -1.9,
         3.2, -2.1,  0.6,  0.8,
        -1.5,  0.9, -3.1,  4.4,
    };
    Matrix *a = nullptr, *b = nullptr, *ab = nullptr;
    Matrix *sum_ab = nullptr, *sum_a = nullptr, *sum_b = nullptr, *sum_a_plus_b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sum_ab, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sum_a, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sum_b, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sum_a_plus_b, 1, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(a, a_vals, rows * cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b, b_vals, rows * cols), MAT_OK);

    /* sum_rows(A + B) == sum_rows(A) + sum_rows(B) */
    EXPECT_MAT_STATUS(mat_add(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_sum_rows(sum_ab, ab), MAT_OK);
    EXPECT_MAT_STATUS(mat_sum_rows(sum_a, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_sum_rows(sum_b, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(sum_a_plus_b, sum_a, sum_b), MAT_OK);

    for (size_t c = 0; c < cols; c++) {
        double lhs = 0.0, rhs = 0.0;
        EXPECT_MAT_STATUS(mat_get(&lhs, sum_ab, 0, c), MAT_OK);
        EXPECT_MAT_STATUS(mat_get(&rhs, sum_a_plus_b, 0, c), MAT_OK);
        EXPECT_NEAR(lhs, rhs, fp_tol(20.0));
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&sum_ab);
    mat_free(&sum_a);
    mat_free(&sum_b);
    mat_free(&sum_a_plus_b);
    return passed;
}

static bool test_sum_rows_property_linearity_scalar(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double scalar = -2.75;
    const double a_vals[12] = {
         1.2, -2.3,  0.5,  3.1,
        -0.4,  4.5, -1.5,  2.2,
         0.8, -1.1,  2.7, -3.3,
    };
    Matrix *a = nullptr, *scaled = nullptr;
    Matrix *sum_scaled = nullptr, *scaled_sum = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&scaled, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sum_scaled, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&scaled_sum, 1, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(a, a_vals, rows * cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(scaled, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(scaled, scalar), MAT_OK);

    /* sum_rows(c * A) == c * sum_rows(A) */
    EXPECT_MAT_STATUS(mat_sum_rows(sum_scaled, scaled), MAT_OK);
    EXPECT_MAT_STATUS(mat_sum_rows(scaled_sum, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(scaled_sum, scalar), MAT_OK);

    for (size_t c = 0; c < cols; c++) {
        double lhs = 0.0, rhs = 0.0;
        EXPECT_MAT_STATUS(mat_get(&lhs, sum_scaled, 0, c), MAT_OK);
        EXPECT_MAT_STATUS(mat_get(&rhs, scaled_sum, 0, c), MAT_OK);
        EXPECT_NEAR(lhs, rhs, fp_tol(50.0));
    }

cleanup:
    mat_free(&a);
    mat_free(&scaled);
    mat_free(&sum_scaled);
    mat_free(&scaled_sum);
    return passed;
}

void run_matrix_sum_rows_tests(void) {
    RUN_TEST(test_sum_rows_null_out);
    RUN_TEST(test_sum_rows_null_in);
    RUN_TEST(test_sum_rows_shape_mismatch_cols);
    RUN_TEST(test_sum_rows_shape_mismatch_out_rows);
    RUN_TEST(test_sum_rows_valid_multi_row);
    RUN_TEST(test_sum_rows_valid_single_row);
    RUN_TEST(test_sum_rows_degenerate_shapes);
    RUN_TEST(test_sum_rows_property_linearity_add);
    RUN_TEST(test_sum_rows_property_linearity_scalar);
}
