#include "math_test_utils.h"

static double fn_affine_square(double x) {
    return (x * x) - (0.5 * x) + 1.0;
}

static double fn_relu(double x) {
    return x > 0.0 ? x : 0.0;
}

/* ---------- 1. Null argument tests ---------- */

static bool test_apply_null_out(void) {
    bool passed = true;
    Matrix *in = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, in), MAT_OK);

    EXPECT_MAT_STATUS(mat_apply(nullptr, in, fn_affine_square), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&in);
    return passed;
}

static bool test_apply_null_in(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_apply(out, nullptr, fn_affine_square), MAT_ERR_NULL_ARG);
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

static bool test_apply_null_fn(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *out = nullptr, *in = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, in), MAT_OK);

    EXPECT_MAT_STATUS(mat_apply(out, in, nullptr), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&in);
    return passed;
}

/* ---------- 2. Shape mismatch test ---------- */

static bool test_apply_shape_mismatch(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *in = nullptr, *out_bad_rows = nullptr, *out_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 4, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, 3, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, in), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);

    /* Row mismatch: out is 4x4, in is 3x4 */
    EXPECT_MAT_STATUS(mat_apply(out_bad_rows, in, fn_affine_square), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: out is 3x5, in is 3x4 */
    EXPECT_MAT_STATUS(mat_apply(out_bad_cols, in, fn_affine_square), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 5; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_cols, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    return passed;
}

/* ---------- 3. Valid cases ---------- */

static bool test_apply_out_of_place(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double in_vals[12] = {
        -3.0, -1.5,  0.0,  0.5,
         1.0,  2.25, -0.25, 4.0,
        -0.1,  0.2,  1.0 / 3.0, -2.0,
    };
    Matrix *out = nullptr, *in = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-99.0, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(in, in_vals, rows * cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_apply(out, in, fn_affine_square), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vin = in_vals[r * cols + c];
            double expected = fn_affine_square(vin);
            double got_out = 0.0, got_in = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_in, in, r, c), MAT_OK);

            EXPECT_NEAR(got_out, expected, fp_tol(fabs(expected)));
            /* Input must remain unchanged */
            EXPECT_TRUE(got_in == vin);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&in);
    return passed;
}

static bool test_apply_in_place(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double in_vals[12] = {
        -3.0, -0.5,  0.0,  0.5,
         1.25, -2.0, 3.5, -4.75,
        -0.1,  0.2, -0.3,  0.4,
    };
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(m, in_vals, rows * cols), MAT_OK);

    /* In-place: out == in */
    EXPECT_MAT_STATUS(mat_apply(m, m, fn_relu), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vin = in_vals[r * cols + c];
            double expected = fn_relu(vin);
            double got = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
            EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_apply_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    Matrix *out = nullptr, *in = nullptr;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];

        EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vin = ((double)(r * cols + c) - 1.5) * 0.5;
                EXPECT_MAT_STATUS(mat_set(vin, in, r, c), MAT_OK);
            }
        }

        EXPECT_MAT_STATUS(mat_apply(out, in, fn_affine_square), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vin = ((double)(r * cols + c) - 1.5) * 0.5;
                double expected = fn_affine_square(vin);
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
                EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
            }
        }

        mat_free(&out);
        mat_free(&in);
    }

cleanup:
    mat_free(&out);
    mat_free(&in);
    return passed;
}

static double fn_relu_of_affine_square(double x) {
    return fn_relu(fn_affine_square(x));
}

/* ---------- 4. Algebraic properties ---------- */

static bool test_apply_property_composition(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double in_vals[12] = {
        -2.5, -1.0,  0.0,  0.25,
         0.5,  1.0, -0.75, 2.0,
        -3.0,  1.5, -0.1,  0.8,
    };
    Matrix *in = nullptr, *step1 = nullptr, *step2 = nullptr, *composed = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&step1, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&step2, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&composed, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(in, in_vals, rows * cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_apply(step1, in, fn_affine_square), MAT_OK);
    EXPECT_MAT_STATUS(mat_apply(step2, step1, fn_relu), MAT_OK);
    EXPECT_MAT_STATUS(mat_apply(composed, in, fn_relu_of_affine_square), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double v1 = 0.0, v2 = 0.0;
            EXPECT_MAT_STATUS(mat_get(&v1, step2, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v2, composed, r, c), MAT_OK);
            EXPECT_NEAR(v1, v2, fp_tol(fmax(fabs(v1), fabs(v2))));
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&step1);
    mat_free(&step2);
    mat_free(&composed);
    return passed;
}

void run_matrix_apply_tests(void) {
    RUN_TEST(test_apply_null_out);
    RUN_TEST(test_apply_null_in);
    RUN_TEST(test_apply_null_fn);
    RUN_TEST(test_apply_shape_mismatch);
    RUN_TEST(test_apply_out_of_place);
    RUN_TEST(test_apply_in_place);
    RUN_TEST(test_apply_degenerate_shapes);
    RUN_TEST(test_apply_property_composition);
}
