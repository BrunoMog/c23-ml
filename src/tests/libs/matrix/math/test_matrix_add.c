#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_add_null_out(void) {
    bool passed = true;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_add(nullptr, a, b), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_add_null_a(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_add(out, nullptr, b), MAT_ERR_NULL_ARG);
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

static bool test_add_null_b(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *out = nullptr, *a = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);

    EXPECT_MAT_STATUS(mat_add(out, a, nullptr), MAT_ERR_NULL_ARG);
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

/* ---------- 2. Shape mismatch tests ---------- */

static bool test_add_shape_mismatch_out(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *a = nullptr, *b = nullptr;
    Matrix *out_bad_rows = nullptr, *out_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 4, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, 3, 5), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(1.0, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);

    /* Row mismatch: out is 4x4, a and b are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out_bad_rows, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: out is 3x5, a and b are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out_bad_cols, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 5; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_cols, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    return passed;
}

static bool test_add_shape_mismatch_a(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *b = nullptr;
    Matrix *a_bad_rows = nullptr, *a_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a_bad_rows, 2, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a_bad_cols, rows, 3), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, a_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, a_bad_cols), MAT_OK);

    /* Row mismatch: a is 2x4, out and b are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out, a_bad_rows, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: a is 3x3, out and b are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out, a_bad_cols, b), MAT_ERR_SHAPE_MISMATCH);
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
    mat_free(&a_bad_rows);
    mat_free(&a_bad_cols);
    return passed;
}

static bool test_add_shape_mismatch_b(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *a = nullptr;
    Matrix *b_bad_rows = nullptr, *b_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b_bad_rows, 5, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b_bad_cols, rows, 2), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, b_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, b_bad_cols), MAT_OK);

    /* Row mismatch: b is 5x4, out and a are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out, a, b_bad_rows), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: b is 3x2, out and a are 3x4 */
    EXPECT_MAT_STATUS(mat_add(out, a, b_bad_cols), MAT_ERR_SHAPE_MISMATCH);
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
    mat_free(&b_bad_rows);
    mat_free(&b_bad_cols);
    return passed;
}

/* ---------- 3. Valid cases (out-of-place and in-place) ---------- */

static bool test_add_out_of_place(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *out = nullptr, *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            double vb = ((double)(c * rows + r) - 4.0) * 0.2;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(out, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            double vb = ((double)(c * rows + r) - 4.0) * 0.2;
            double got_out = 0.0, got_a = 0.0, got_b = 0.0;
            double scale = fmax(fabs(va), fabs(vb));

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_out, va + vb, fp_tol(scale));
            /* Inputs must remain unchanged */
            EXPECT_TRUE(got_a == va);
            EXPECT_TRUE(got_b == vb);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_add_in_place_out_eq_a(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = (double)(r * 10 + c) * 0.1;
            double vb = -((double)(r + c) * 0.3);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(a, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = (double)(r * 10 + c) * 0.1;
            double vb = -((double)(r + c) * 0.3);
            double got_a = 0.0, got_b = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_a, va + vb, fp_tol(fmax(fabs(va), fabs(vb))));
            EXPECT_TRUE(got_b == vb);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_add_in_place_out_eq_b(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * 3 + c) - 2.0) * 0.15;
            double vb = (double)(c * 5 + r) * 0.25;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(b, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * 3 + c) - 2.0) * 0.15;
            double vb = (double)(c * 5 + r) * 0.25;
            double got_a = 0.0, got_b = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_b, va + vb, fp_tol(fmax(fabs(va), fabs(vb))));
            EXPECT_TRUE(got_a == va);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_add_in_place_same_inputs(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *out = nullptr, *a = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 6.0) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(out, a, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 6.0) * (1.0 / 3.0);
            double got_out = 0.0, got_a = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);

            EXPECT_NEAR(got_out, 2.0 * va, fp_tol(fabs(2.0 * va)));
            EXPECT_TRUE(got_a == va);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    return passed;
}

static bool test_add_in_place_all_aliased(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 4.0) * 0.7;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add(a, a, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 4.0) * 0.7;
            double got_a = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_NEAR(got_a, 2.0 * va, fp_tol(fabs(2.0 * va)));
        }
    }

cleanup:
    mat_free(&a);
    return passed;
}

/* ---------- 4. Mathematical properties ---------- */

static bool test_add_property_commutativity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr, *ab = nullptr, *ba = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ba, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(c * rows + r) - 3.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    /* A + B == B + A */
    EXPECT_MAT_STATUS(mat_add(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(ba, b, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vb = 0.0, vab = 0.0, vba = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vb, b, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vba, ba, r, c), MAT_OK);

            double scale = fmax(fabs(va), fabs(vb));
            EXPECT_NEAR(vab, vba, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&ba);
    return passed;
}

static bool test_add_property_associativity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *tmp = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&tmp, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    /* Values intentionally include non-exact binary fractions and differing scales
     * so (a + b) + c and a + (b + c) can differ by IEEE 754 rounding. */
    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double va = (r == 0 && col == 0) ? 1e6 : ((double)(r * cols + col) + 1.0) * 0.1;
            double vb = 0.2;
            double vc = (r == 0 && col == 0) ? -1e6 : -0.3 * ((double)(col + 1));
            EXPECT_MAT_STATUS(mat_set(va, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vc, c, r, col), MAT_OK);
        }
    }

    /* lhs = (A + B) + C */
    EXPECT_MAT_STATUS(mat_add(tmp, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(lhs, tmp, c), MAT_OK);

    /* rhs = A + (B + C) */
    EXPECT_MAT_STATUS(mat_add(tmp, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, a, tmp), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double va = 0.0, vb = 0.0, vc = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vb, b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vc, c, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);

            double scale = fmax(fmax(fabs(va), fabs(vb)), fabs(vc));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&tmp);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_add_property_identity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *zero = nullptr, *out_right = nullptr, *out_left = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&zero, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.5) * 0.1;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* A + 0 == A and 0 + A == A (mat_create returns a zero-initialized matrix) */
    EXPECT_MAT_STATUS(mat_add(out_right, a, zero), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(out_left, zero, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vr = 0.0, vl = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vr, out_right, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vl, out_left, r, c), MAT_OK);

            double tol = fp_tol(fabs(va));
            EXPECT_NEAR(vr, va, tol);
            EXPECT_NEAR(vl, va, tol);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&zero);
    mat_free(&out_right);
    mat_free(&out_left);
    return passed;
}

static bool test_add_property_inverse(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *neg_a = nullptr, *out_right = nullptr, *out_left = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(-va, neg_a, r, c), MAT_OK);
        }
    }

    /* A + (-A) == 0 and (-A) + A == 0 */
    EXPECT_MAT_STATUS(mat_add(out_right, a, neg_a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(out_left, neg_a, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vr = 0.0, vl = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vr, out_right, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vl, out_left, r, c), MAT_OK);

            double tol = fp_tol(fabs(va));
            EXPECT_NEAR(vr, 0.0, tol);
            EXPECT_NEAR(vl, 0.0, tol);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&neg_a);
    mat_free(&out_right);
    mat_free(&out_left);
    return passed;
}

static bool test_add_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];
        Matrix *out = nullptr, *a = nullptr, *b = nullptr;

        EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.25;
                double vb = ((double)(r + c) + 0.5) * 0.4;
                EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
            }
        }

        EXPECT_MAT_STATUS(mat_add(out, a, b), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.25;
                double vb = ((double)(r + c) + 0.5) * 0.4;
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
                EXPECT_NEAR(got, va + vb, fp_tol(fmax(fabs(va), fabs(vb))));
            }
        }

        mat_free(&out);
        mat_free(&a);
        mat_free(&b);
        continue;

cleanup:
        mat_free(&out);
        mat_free(&a);
        mat_free(&b);
        return passed;
    }

    return passed;
}

void run_matrix_add_tests(void) {
    RUN_TEST(test_add_null_out);
    RUN_TEST(test_add_null_a);
    RUN_TEST(test_add_null_b);
    RUN_TEST(test_add_shape_mismatch_out);
    RUN_TEST(test_add_shape_mismatch_a);
    RUN_TEST(test_add_shape_mismatch_b);
    RUN_TEST(test_add_out_of_place);
    RUN_TEST(test_add_in_place_out_eq_a);
    RUN_TEST(test_add_in_place_out_eq_b);
    RUN_TEST(test_add_in_place_same_inputs);
    RUN_TEST(test_add_in_place_all_aliased);
    RUN_TEST(test_add_degenerate_shapes);
    RUN_TEST(test_add_property_commutativity);
    RUN_TEST(test_add_property_associativity);
    RUN_TEST(test_add_property_identity);
    RUN_TEST(test_add_property_inverse);
}
