#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_mul_null_out(void) {
    bool passed = true;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(nullptr, a, b), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_mul_null_a(void) {
    bool passed = true;
    const size_t rows = 2, cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(out, nullptr, b), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&b);
    return passed;
}

static bool test_mul_null_b(void) {
    bool passed = true;
    const size_t rows = 2, cols = 4;
    const double sentinel = -3.25;
    Matrix *out = nullptr, *a = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(out, a, nullptr), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    return passed;
}

/* ---------- 2. Aliasing tests ---------- */

static bool test_mul_aliasing_out_eq_a(void) {
    bool passed = true;
    const size_t n = 3;
    const double sentinel = 11.0;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, b), MAT_OK);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wrestrict"
#endif
    EXPECT_MAT_STATUS(mat_mul(a, a, b), MAT_ERR_ALIASING);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, a, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_mul_aliasing_out_eq_b(void) {
    bool passed = true;
    const size_t n = 3;
    const double sentinel = -13.0;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, b), MAT_OK);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wrestrict"
#endif
    EXPECT_MAT_STATUS(mat_mul(b, a, b), MAT_ERR_ALIASING);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, b, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

/* ---------- 3. Shape mismatch tests ---------- */

static bool test_mul_shape_mismatch_a_cols_b_rows(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *a = nullptr, *b = nullptr;

    /* a is 2x3, b is 2x4 (a->cols != b->rows), out is 2x4 */
    EXPECT_MAT_STATUS(mat_create(&out, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(out, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_mul_shape_mismatch_out_rows_a_rows(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *a = nullptr, *b = nullptr;

    /* a is 2x3, b is 3x4, out is 3x4 (out->rows != a->rows) */
    EXPECT_MAT_STATUS(mat_create(&out, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(out, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_mul_shape_mismatch_b_cols_out_cols(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *a = nullptr, *b = nullptr;

    /* a is 2x3, b is 3x4, out is 2x5 (b->cols != out->cols) */
    EXPECT_MAT_STATUS(mat_create(&out, 2, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(out, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 5; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    mat_free(&b);
    return passed;
}

/* ---------- 4. Valid cases ---------- */

static bool test_mul_valid_rectangular(void) {
    bool passed = true;
    const double a_vals[2][3] = {
        { 1.0,  2.0, -3.0 },
        { 4.0, -5.0,  6.0 },
    };
    const double b_vals[3][4] = {
        {  7.0,  8.0,  9.0,  10.0 },
        { 11.0, 12.0, 13.0,  14.0 },
        { 15.0, 16.0, 17.0,  18.0 },
    };
    const double expected[2][4] = {
        { -16.0, -16.0, -16.0, -16.0 },
        {  63.0,  68.0,  73.0,  78.0 },
    };
    Matrix *a = nullptr, *b = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 2, 4), MAT_OK);
    /* Pre-populate out to ensure mat_mul overwrites dirty buffers */
    EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            EXPECT_MAT_STATUS(mat_set(a_vals[r][c], a, r, c), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            EXPECT_MAT_STATUS(mat_set(b_vals[r][c], b, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul(out, a, b), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
            EXPECT_NEAR(got, expected[r][c], fp_tol(fabs(expected[r][c])));
        }
    }

    /* Inputs must remain unchanged */
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, a, r, c), MAT_OK);
            EXPECT_TRUE(got == a_vals[r][c]);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, b, r, c), MAT_OK);
            EXPECT_TRUE(got == b_vals[r][c]);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&out);
    return passed;
}

static bool test_mul_valid_same_inputs(void) {
    bool passed = true;
    const size_t n = 3;
    Matrix *a = nullptr, *a_copy = nullptr, *out_aliased = nullptr, *out_ref = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a_copy, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_aliased, n, n), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_ref, n, n), MAT_OK);

    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            double va = ((double)(r * n + c) - 3.5) * 0.3;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }
    EXPECT_MAT_STATUS(mat_copy(a_copy, a), MAT_OK);

    /* a == b is explicitly allowed for A * A */
    EXPECT_MAT_STATUS(mat_mul(out_aliased, a, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(out_ref, a, a_copy), MAT_OK);

    for (size_t r = 0; r < n; r++) {
        for (size_t c = 0; c < n; c++) {
            double got = 0.0, expected = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, out_aliased, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&expected, out_ref, r, c), MAT_OK);
            EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&a_copy);
    mat_free(&out_aliased);
    mat_free(&out_ref);
    return passed;
}

/* ---------- 5. Mathematical properties ---------- */

static bool test_mul_property_associativity(void) {
    bool passed = true;
    /* A(2x3), B(3x4), C(4x2) -> (A*B)*C and A*(B*C) are both 2x2 */
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *ab = nullptr, *bc = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 2), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + (1.0 / 3.0), a, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * 0.2 - (1.0 / 7.0), b, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 4; r++) {
        for (size_t col = 0; col < 2; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 2 + col) - 3.5) * 0.3, c, r, col), MAT_OK);
        }
    }

    /* lhs = (A * B) * C */
    EXPECT_MAT_STATUS(mat_mul(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(lhs, ab, c), MAT_OK);

    /* rhs = A * (B * C) */
    EXPECT_MAT_STATUS(mat_mul(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(rhs, a, bc), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 2; col++) {
            double vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);

            double scale = fmax(fabs(vlhs), fabs(vrhs));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(scale, 10.0)));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&ab);
    mat_free(&bc);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_property_distributivity_add_left(void) {
    bool passed = true;
    /* A(2x3) * (B(3x4) + C(3x4)) == A*B + A*C */
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *bc = nullptr, *lhs = nullptr, *ab = nullptr, *ac = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 4), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + 0.2, a, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * (1.0 / 3.0), b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(((double)(col * 3 + r) - 4.0) * 0.2 - (1.0 / 7.0), c, r, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(lhs, a, bc), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, ab, ac), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 4; col++) {
            double vlhs = 0.0, vrhs = 0.0, vab = 0.0, vac = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(vab), fabs(vac)), 10.0);
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&bc);
    mat_free(&lhs);
    mat_free(&ab);
    mat_free(&ac);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_property_distributivity_add_right(void) {
    bool passed = true;
    /* (A(2x3) + B(2x3)) * C(3x4) == A*C + B*C */
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *ab = nullptr, *lhs = nullptr, *ac = nullptr, *bc = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 4), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + 0.2, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(((double)(col * 2 + r) - 3.0) * (1.0 / 3.0), b, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * 0.2 - (1.0 / 7.0), c, r, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(lhs, ab, c), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, ac, bc), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 4; col++) {
            double vlhs = 0.0, vrhs = 0.0, vac = 0.0, vbc = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vbc, bc, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(vac), fabs(vbc)), 10.0);
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&ab);
    mat_free(&lhs);
    mat_free(&ac);
    mat_free(&bc);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_property_distributivity_sub_left(void) {
    bool passed = true;
    /* A(2x3) * (B(3x4) - C(3x4)) == A*B - A*C */
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *bc = nullptr, *lhs = nullptr, *ab = nullptr, *ac = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 4), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + 0.2, a, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * (1.0 / 3.0), b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(((double)(col * 3 + r) - 4.0) * 0.2 - (1.0 / 7.0), c, r, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_sub(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(lhs, a, bc), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_sub(rhs, ab, ac), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 4; col++) {
            double vlhs = 0.0, vrhs = 0.0, vab = 0.0, vac = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(vab), fabs(vac)), 10.0);
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&bc);
    mat_free(&lhs);
    mat_free(&ab);
    mat_free(&ac);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_property_distributivity_sub_right(void) {
    bool passed = true;
    /* (A(2x3) - B(2x3)) * C(3x4) == A*C - B*C */
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *ab = nullptr, *lhs = nullptr, *ac = nullptr, *bc = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 4), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + 0.2, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(((double)(col * 2 + r) - 3.0) * (1.0 / 3.0), b, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * 0.2 - (1.0 / 7.0), c, r, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_sub(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(lhs, ab, c), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_sub(rhs, ac, bc), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 4; col++) {
            double vlhs = 0.0, vrhs = 0.0, vac = 0.0, vbc = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vbc, bc, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(vac), fabs(vbc)), 10.0);
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&ab);
    mat_free(&lhs);
    mat_free(&ac);
    mat_free(&bc);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_property_scalar_mixed_associativity(void) {
    bool passed = true;
    const double s = -2.3;
    /* s * (A * B) == (s * A) * B == A * (s * B) */
    Matrix *a = nullptr, *b = nullptr, *sa = nullptr, *sb = nullptr;
    Matrix *out_s_ab = nullptr, *out_sa_b = nullptr, *out_a_sb = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sa, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sb, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_s_ab, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_sa_b, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_a_sb, 2, 4), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 3; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 3 + col) - 2.0) * 0.1 + (1.0 / 3.0), a, r, col), MAT_OK);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t col = 0; col < 4; col++) {
            EXPECT_MAT_STATUS(mat_set(((double)(r * 4 + col) - 5.0) * 0.2 - (1.0 / 7.0), b, r, col), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul(out_s_ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(out_s_ab, s), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(sa, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sa, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(out_sa_b, sa, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(sb, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sb, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(out_a_sb, a, sb), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t col = 0; col < 4; col++) {
            double v1 = 0.0, v2 = 0.0, v3 = 0.0;
            EXPECT_MAT_STATUS(mat_get(&v1, out_s_ab, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v2, out_sa_b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v3, out_a_sb, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(v1), fabs(v2)), fmax(fabs(v3), 10.0));
            EXPECT_NEAR(v1, v2, fp_tol(scale));
            EXPECT_NEAR(v1, v3, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&sa);
    mat_free(&sb);
    mat_free(&out_s_ab);
    mat_free(&out_sa_b);
    mat_free(&out_a_sb);
    return passed;
}

static bool test_mul_property_identity(void) {
    bool passed = true;
    /* I_2 * A(2x3) == A and A(2x3) * I_3 == A */
    Matrix *a = nullptr, *id2 = nullptr, *id3 = nullptr;
    Matrix *out_left = nullptr, *out_right = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&id2, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&id3, 3, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, 2, 3), MAT_OK);

    for (size_t i = 0; i < 2; i++) {
        EXPECT_MAT_STATUS(mat_set(1.0, id2, i, i), MAT_OK);
    }
    for (size_t i = 0; i < 3; i++) {
        EXPECT_MAT_STATUS(mat_set(1.0, id3, i, i), MAT_OK);
    }
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.5) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul(out_left, id2, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(out_right, a, id3), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = 0.0, vl = 0.0, vr = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vl, out_left, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vr, out_right, r, c), MAT_OK);

            double tol = fp_tol(fabs(va));
            EXPECT_NEAR(vl, va, tol);
            EXPECT_NEAR(vr, va, tol);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&id2);
    mat_free(&id3);
    mat_free(&out_left);
    mat_free(&out_right);
    return passed;
}

static bool test_mul_property_zero(void) {
    bool passed = true;
    /* 0(4x2) * A(2x3) == 0(4x3) and A(2x3) * 0(3x5) == 0(2x5) */
    Matrix *a = nullptr, *zero_left = nullptr, *zero_right = nullptr;
    Matrix *out_left = nullptr, *out_right = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&zero_left, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&zero_right, 3, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, 4, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, 2, 5), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(99.0, out_left), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-99.0, out_right), MAT_OK);
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double va = ((double)(r * 3 + c) - 2.5) * 1.7;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul(out_left, zero_left, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(out_right, a, zero_right), MAT_OK);

    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 3; c++) {
            double got = 1.0;
            EXPECT_MAT_STATUS(mat_get(&got, out_left, r, c), MAT_OK);
            EXPECT_NEAR(got, 0.0, fp_tol(0.0));
        }
    }
    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 5; c++) {
            double got = 1.0;
            EXPECT_MAT_STATUS(mat_get(&got, out_right, r, c), MAT_OK);
            EXPECT_NEAR(got, 0.0, fp_tol(0.0));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&zero_left);
    mat_free(&zero_right);
    mat_free(&out_left);
    mat_free(&out_right);
    return passed;
}

static bool test_mul_valid_degenerate_shapes(void) {
    bool passed = true;
    Matrix *s_a = nullptr, *s_b = nullptr, *s_out = nullptr;
    Matrix *row_v = nullptr, *col_v = nullptr, *dot_out = nullptr;
    Matrix *col_u = nullptr, *row_w = nullptr, *outer_out = nullptr;

    /* 1x1 * 1x1 -> 1x1 */
    EXPECT_MAT_STATUS(mat_create(&s_a, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&s_b, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&s_out, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(999.0, s_out), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(-3.5, s_a, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_set(4.25, s_b, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul(s_out, s_a, s_b), MAT_OK);
    {
        double got = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got, s_out, 0, 0), MAT_OK);
        EXPECT_NEAR(got, -14.875, fp_tol(14.875));
    }

    /* Dot product: (1x4) * (4x1) -> (1x1) */
    const double rv[4] = { 1.0, -2.0, 3.5, 4.0 };
    const double cv[4] = { 2.0,  5.0, -2.0, 0.5 };
    EXPECT_MAT_STATUS(mat_create(&row_v, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&col_v, 4, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&dot_out, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-777.0, dot_out), MAT_OK);
    for (size_t i = 0; i < 4; i++) {
        EXPECT_MAT_STATUS(mat_set(rv[i], row_v, 0, i), MAT_OK);
        EXPECT_MAT_STATUS(mat_set(cv[i], col_v, i, 0), MAT_OK);
    }
    EXPECT_MAT_STATUS(mat_mul(dot_out, row_v, col_v), MAT_OK);
    {
        double got = 0.0;
        /* 1*2 + (-2)*5 + 3.5*(-2) + 4*0.5 = 2 - 10 - 7 + 2 = -13.0 */
        EXPECT_MAT_STATUS(mat_get(&got, dot_out, 0, 0), MAT_OK);
        EXPECT_NEAR(got, -13.0, fp_tol(13.0));
    }

    /* Outer product: (3x1) * (1x4) -> (3x4) */
    const double u[3] = { 2.0, -3.0, 0.5 };
    const double w[4] = { 1.5, -4.0, 2.0, 6.0 };
    EXPECT_MAT_STATUS(mat_create(&col_u, 3, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_w, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&outer_out, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(555.0, outer_out), MAT_OK);
    for (size_t r = 0; r < 3; r++) {
        EXPECT_MAT_STATUS(mat_set(u[r], col_u, r, 0), MAT_OK);
    }
    for (size_t c = 0; c < 4; c++) {
        EXPECT_MAT_STATUS(mat_set(w[c], row_w, 0, c), MAT_OK);
    }
    EXPECT_MAT_STATUS(mat_mul(outer_out, col_u, row_w), MAT_OK);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            double expected = u[r] * w[c];
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, outer_out, r, c), MAT_OK);
            EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
        }
    }

cleanup:
    mat_free(&s_a);
    mat_free(&s_b);
    mat_free(&s_out);
    mat_free(&row_v);
    mat_free(&col_v);
    mat_free(&dot_out);
    mat_free(&col_u);
    mat_free(&row_w);
    mat_free(&outer_out);
    return passed;
}

void run_matrix_mul_tests(void) {
    RUN_TEST(test_mul_null_out);
    RUN_TEST(test_mul_null_a);
    RUN_TEST(test_mul_null_b);
    RUN_TEST(test_mul_aliasing_out_eq_a);
    RUN_TEST(test_mul_aliasing_out_eq_b);
    RUN_TEST(test_mul_shape_mismatch_a_cols_b_rows);
    RUN_TEST(test_mul_shape_mismatch_out_rows_a_rows);
    RUN_TEST(test_mul_shape_mismatch_b_cols_out_cols);
    RUN_TEST(test_mul_valid_rectangular);
    RUN_TEST(test_mul_valid_same_inputs);
    RUN_TEST(test_mul_valid_degenerate_shapes);
    RUN_TEST(test_mul_property_associativity);
    RUN_TEST(test_mul_property_distributivity_add_left);
    RUN_TEST(test_mul_property_distributivity_add_right);
    RUN_TEST(test_mul_property_distributivity_sub_left);
    RUN_TEST(test_mul_property_distributivity_sub_right);
    RUN_TEST(test_mul_property_scalar_mixed_associativity);
    RUN_TEST(test_mul_property_identity);
    RUN_TEST(test_mul_property_zero);
}
