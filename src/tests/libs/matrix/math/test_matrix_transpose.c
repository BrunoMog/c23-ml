#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_transpose_null_out(void) {
    bool passed = true;
    Matrix *input = nullptr;

    EXPECT_MAT_STATUS(mat_create(&input, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, input), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(nullptr, input), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&input);
    return passed;
}

static bool test_transpose_null_input(void) {
    bool passed = true;
    const size_t rows = 3, cols = 2;
    const double sentinel = 7.5;
    Matrix *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(out, nullptr), MAT_ERR_NULL_ARG);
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

/* ---------- 2. Aliasing test ---------- */

static bool test_transpose_aliasing_out_eq_input(void) {
    bool passed = true;
    const size_t n = 3;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, n, n), MAT_OK);
    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            EXPECT_MAT_STATUS(mat_set((double)(r * 10 + c), m, r, c), MAT_OK);
        }
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wrestrict"
#endif
    EXPECT_MAT_STATUS(mat_transpose(m, m), MAT_ERR_ALIASING);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            double val = -1.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, r, c), MAT_OK);
            EXPECT_TRUE(val == (double)(r * 10 + c));
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

/* ---------- 3. Shape mismatch tests ---------- */

static bool test_transpose_shape_mismatch_out_cols_input_rows(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *input = nullptr, *out = nullptr;

    /* input is 2x3, out is 3x4 (out->rows == input->cols, out->cols != input->rows) */
    EXPECT_MAT_STATUS(mat_create(&input, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(out, input), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&input);
    mat_free(&out);
    return passed;
}

static bool test_transpose_shape_mismatch_out_rows_input_cols(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *input = nullptr, *out = nullptr;

    /* input is 2x3, out is 4x2 (out->cols == input->rows, out->rows != input->cols) */
    EXPECT_MAT_STATUS(mat_create(&input, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(out, input), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 2; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&input);
    mat_free(&out);
    return passed;
}

/* ---------- 4. Valid case ---------- */

static bool test_transpose_valid_rectangular(void) {
    bool passed = true;
    const double input_vals[2][3] = {
        {  1.5, -2.25,  3.75 },
        { -4.0,  5.5,  -6.125 },
    };
    Matrix *input = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&input, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 3, 2), MAT_OK);
    /* Pre-populate out to ensure mat_transpose overwrites dirty buffers */
    EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            EXPECT_MAT_STATUS(mat_set(input_vals[r][c], input, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_transpose(out, input), MAT_OK);

    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
            EXPECT_TRUE(got == input_vals[c][r]);
        }
    }

    /* Input must remain unchanged */
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, input, r, c), MAT_OK);
            EXPECT_TRUE(got == input_vals[r][c]);
        }
    }

cleanup:
    mat_free(&input);
    mat_free(&out);
    return passed;
}

/* ---------- 5. Mathematical properties ---------- */

static bool test_transpose_property_involution(void) {
    bool passed = true;
    Matrix *a = nullptr, *at = nullptr, *att = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&at, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&att, 2, 3), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.5) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* (A^T)^T == A */
    EXPECT_MAT_STATUS(mat_transpose(at, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(att, at), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = 0.0, vatt = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vatt, att, r, c), MAT_OK);
            EXPECT_TRUE(vatt == va);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&at);
    mat_free(&att);
    return passed;
}

static bool test_transpose_property_linearity_add(void) {
    bool passed = true;
    Matrix *a = nullptr, *b = nullptr, *ab = nullptr;
    Matrix *at = nullptr, *bt = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&at, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bt, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 3, 2), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(c * 2 + r) - 3.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    /* (A + B)^T == A^T + B^T */
    EXPECT_MAT_STATUS(mat_add(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(lhs, ab), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(at, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(bt, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, at, bt), MAT_OK);

    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vlhs = 0.0, vrhs = 0.0, vat = 0.0, vbt = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vat, at, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vbt, bt, r, c), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vat), fabs(vbt))));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&at);
    mat_free(&bt);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_transpose_property_linearity_sub(void) {
    bool passed = true;
    Matrix *a = nullptr, *b = nullptr, *ab = nullptr;
    Matrix *at = nullptr, *bt = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&at, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bt, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 3, 2), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(c * 2 + r) - 3.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    /* (A - B)^T == A^T - B^T */
    EXPECT_MAT_STATUS(mat_sub(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(lhs, ab), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(at, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(bt, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_sub(rhs, at, bt), MAT_OK);

    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vlhs = 0.0, vrhs = 0.0, vat = 0.0, vbt = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vat, at, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vbt, bt, r, c), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vat), fabs(vbt))));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&at);
    mat_free(&bt);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_transpose_property_linearity_scalar(void) {
    bool passed = true;
    const double s = -2.3;
    Matrix *a = nullptr, *sa = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sa, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 3, 2), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.5) * 0.1 + (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* (s * A)^T == s * (A^T) */
    EXPECT_MAT_STATUS(mat_copy(sa, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sa, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(lhs, sa), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(rhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(rhs, s), MAT_OK);

    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vlhs), fabs(vrhs))));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&sa);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_transpose_property_product(void) {
    bool passed = true;
    /* A(2x3), B(3x4) -> (A * B)^T (4x2) == B^T (4x3) * A^T (3x2) */
    Matrix *a = nullptr, *b = nullptr, *ab = nullptr;
    Matrix *at = nullptr, *bt = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&at, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bt, 4, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 4, 2), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + c) - 2.0) * 0.1 + (1.0 / 3.0), a, r, c), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + c) - 5.0) * 0.2 - (1.0 / 7.0), b, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(lhs, ab), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(at, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(bt, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(rhs, bt, at), MAT_OK);

    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fmax(fabs(vlhs), fabs(vrhs)), 10.0);
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&at);
    mat_free(&bt);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_transpose_valid_degenerate_shapes(void) {
    bool passed = true;
    Matrix *s_in = nullptr, *s_out = nullptr;
    Matrix *row_v = nullptr, *col_out = nullptr;
    Matrix *col_v = nullptr, *row_out = nullptr;

    /* 1x1 -> 1x1 */
    EXPECT_MAT_STATUS(mat_create(&s_in, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&s_out, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(999.0, s_out), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-7.25, s_in, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(s_out, s_in), MAT_OK);
    {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, s_out, 0, 0), MAT_OK);
        EXPECT_TRUE(got == -7.25);
    }

    /* 1x4 -> 4x1 */
    const double vals[4] = { 1.5, -2.0, 3.25, -4.75 };
    EXPECT_MAT_STATUS(mat_create(&row_v, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&col_out, 4, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(888.0, col_out), MAT_OK);
    for (size_t i = 0; i < 4; i++) {
        EXPECT_MAT_STATUS(mat_set(vals[i], row_v, 0, i), MAT_OK);
    }
    EXPECT_MAT_STATUS(mat_transpose(col_out, row_v), MAT_OK);
    for (size_t i = 0; i < 4; i++) {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, col_out, i, 0), MAT_OK);
        EXPECT_TRUE(got == vals[i]);
    }

    /* 4x1 -> 1x4 */
    EXPECT_MAT_STATUS(mat_create(&col_v, 4, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_out, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-888.0, row_out), MAT_OK);
    for (size_t i = 0; i < 4; i++) {
        EXPECT_MAT_STATUS(mat_set(vals[i], col_v, i, 0), MAT_OK);
    }
    EXPECT_MAT_STATUS(mat_transpose(row_out, col_v), MAT_OK);
    for (size_t i = 0; i < 4; i++) {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, row_out, 0, i), MAT_OK);
        EXPECT_TRUE(got == vals[i]);
    }

cleanup:
    mat_free(&s_in);
    mat_free(&s_out);
    mat_free(&row_v);
    mat_free(&col_out);
    mat_free(&col_v);
    mat_free(&row_out);
    return passed;
}

void run_matrix_transpose_tests(void) {
    RUN_TEST(test_transpose_null_out);
    RUN_TEST(test_transpose_null_input);
    RUN_TEST(test_transpose_aliasing_out_eq_input);
    RUN_TEST(test_transpose_shape_mismatch_out_cols_input_rows);
    RUN_TEST(test_transpose_shape_mismatch_out_rows_input_cols);
    RUN_TEST(test_transpose_valid_rectangular);
    RUN_TEST(test_transpose_valid_degenerate_shapes);
    RUN_TEST(test_transpose_property_involution);
    RUN_TEST(test_transpose_property_linearity_add);
    RUN_TEST(test_transpose_property_linearity_sub);
    RUN_TEST(test_transpose_property_linearity_scalar);
    RUN_TEST(test_transpose_property_product);
}
