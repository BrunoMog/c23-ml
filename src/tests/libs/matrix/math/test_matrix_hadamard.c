#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_hadamard_null_out(void) {
    bool passed = true;
    Matrix *a = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(nullptr, a, b), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_hadamard_null_a(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr, *b = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(out, nullptr, b), MAT_ERR_NULL_ARG);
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

static bool test_hadamard_null_b(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *out = nullptr, *a = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, a), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(out, a, nullptr), MAT_ERR_NULL_ARG);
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

static bool test_hadamard_shape_mismatch_out(void) {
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
    EXPECT_MAT_STATUS(mat_hadamard(out_bad_rows, a, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: out is 3x5, a and b are 3x4 */
    EXPECT_MAT_STATUS(mat_hadamard(out_bad_cols, a, b), MAT_ERR_SHAPE_MISMATCH);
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

static bool test_hadamard_shape_mismatch_a(void) {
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
    EXPECT_MAT_STATUS(mat_hadamard(out, a_bad_rows, b), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: a is 3x3, out and b are 3x4 */
    EXPECT_MAT_STATUS(mat_hadamard(out, a_bad_cols, b), MAT_ERR_SHAPE_MISMATCH);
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

static bool test_hadamard_shape_mismatch_b(void) {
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
    EXPECT_MAT_STATUS(mat_hadamard(out, a, b_bad_rows), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch: b is 3x2, out and a are 3x4 */
    EXPECT_MAT_STATUS(mat_hadamard(out, a, b_bad_cols), MAT_ERR_SHAPE_MISMATCH);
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

static bool test_hadamard_out_of_place(void) {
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

    EXPECT_MAT_STATUS(mat_hadamard(out, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            double vb = ((double)(c * rows + r) - 4.0) * 0.2;
            double expected = va * vb;
            double got_out = 0.0, got_a = 0.0, got_b = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_out, expected, fp_tol(fabs(expected)));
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

static bool test_hadamard_in_place_out_eq_a(void) {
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

    EXPECT_MAT_STATUS(mat_hadamard(a, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = (double)(r * 10 + c) * 0.1;
            double vb = -((double)(r + c) * 0.3);
            double expected = va * vb;
            double got_a = 0.0, got_b = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_a, expected, fp_tol(fabs(expected)));
            EXPECT_TRUE(got_b == vb);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_hadamard_in_place_out_eq_b(void) {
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

    EXPECT_MAT_STATUS(mat_hadamard(b, a, b), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * 3 + c) - 2.0) * 0.15;
            double vb = (double)(c * 5 + r) * 0.25;
            double expected = va * vb;
            double got_a = 0.0, got_b = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_b, b, r, c), MAT_OK);

            EXPECT_NEAR(got_b, expected, fp_tol(fabs(expected)));
            EXPECT_TRUE(got_a == va);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    return passed;
}

static bool test_hadamard_in_place_same_inputs(void) {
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

    EXPECT_MAT_STATUS(mat_hadamard(out, a, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 6.0) * (1.0 / 3.0);
            double expected = va * va;
            double got_out = 0.0, got_a = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);

            EXPECT_NEAR(got_out, expected, fp_tol(fabs(expected)));
            EXPECT_TRUE(got_a == va);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&a);
    return passed;
}

static bool test_hadamard_in_place_all_aliased(void) {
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

    EXPECT_MAT_STATUS(mat_hadamard(a, a, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 4.0) * 0.7;
            double expected = va * va;
            double got_a = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_a, a, r, c), MAT_OK);
            EXPECT_NEAR(got_a, expected, fp_tol(fabs(expected)));
        }
    }

cleanup:
    mat_free(&a);
    return passed;
}

/* ---------- 4. Mathematical properties ---------- */

static bool test_hadamard_property_commutativity(void) {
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

    /* A (*) B == B (*) A */
    EXPECT_MAT_STATUS(mat_hadamard(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(ba, b, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vab = 0.0, vba = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vba, ba, r, c), MAT_OK);

            EXPECT_NEAR(vab, vba, fp_tol(fmax(fabs(vab), fabs(vba))));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&ab);
    mat_free(&ba);
    return passed;
}

static bool test_hadamard_property_associativity(void) {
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

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double va = ((double)(r * cols + col) - 5.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(col * rows + r) - 3.0) * 0.2 - (1.0 / 7.0);
            double vc = ((double)(r + col) - 2.5) * 0.3;
            EXPECT_MAT_STATUS(mat_set(va, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vc, c, r, col), MAT_OK);
        }
    }

    /* (A (*) B) (*) C == A (*) (B (*) C) */
    EXPECT_MAT_STATUS(mat_hadamard(tmp, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(lhs, tmp, c), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(tmp, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(rhs, a, tmp), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vlhs), fabs(vrhs))));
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

static bool test_hadamard_property_distributivity_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *bc = nullptr, *lhs = nullptr, *ab = nullptr, *ac = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double va = ((double)(r * cols + col) - 5.0) * 0.1 + 0.2;
            double vb = ((double)(col * rows + r) - 3.0) * (1.0 / 3.0);
            double vc = ((double)(r + col) - 4.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vc, c, r, col), MAT_OK);
        }
    }

    /* A (*) (B + C) == (A (*) B) + (A (*) C) */
    EXPECT_MAT_STATUS(mat_add(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(lhs, a, bc), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, ab, ac), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double vlhs = 0.0, vrhs = 0.0, vab = 0.0, vac = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vab), fabs(vac))));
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

static bool test_hadamard_property_distributivity_sub(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *b = nullptr, *c = nullptr;
    Matrix *bc = nullptr, *lhs = nullptr, *ab = nullptr, *ac = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bc, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ac, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double va = ((double)(r * cols + col) - 5.0) * 0.1 + 0.2;
            double vb = ((double)(col * rows + r) - 3.0) * (1.0 / 3.0);
            double vc = ((double)(r + col) - 4.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vc, c, r, col), MAT_OK);
        }
    }

    /* A (*) (B - C) == (A (*) B) - (A (*) C) */
    EXPECT_MAT_STATUS(mat_sub(bc, b, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(lhs, a, bc), MAT_OK);

    EXPECT_MAT_STATUS(mat_hadamard(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(ac, a, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_sub(rhs, ab, ac), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            double vlhs = 0.0, vrhs = 0.0, vab = 0.0, vac = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, ab, r, col), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vac, ac, r, col), MAT_OK);

            EXPECT_NEAR(vlhs, vrhs, fp_tol(fmax(fabs(vab), fabs(vac))));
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

static bool test_hadamard_property_scalar_compatibility(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s = -2.3;
    Matrix *a = nullptr, *b = nullptr, *sa = nullptr, *sb = nullptr;
    Matrix *out_s_ab = nullptr, *out_sa_b = nullptr, *out_a_sb = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sa, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sb, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_s_ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_sa_b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_a_sb, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(c * rows + r) - 3.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    /* s * (A (*) B) == (s * A) (*) B == A (*) (s * B) */
    EXPECT_MAT_STATUS(mat_hadamard(out_s_ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(out_s_ab, s), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(sa, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sa, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(out_sa_b, sa, b), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(sb, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sb, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(out_a_sb, a, sb), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double v1 = 0.0, v2 = 0.0, v3 = 0.0;
            EXPECT_MAT_STATUS(mat_get(&v1, out_s_ab, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v2, out_sa_b, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v3, out_a_sb, r, c), MAT_OK);

            double scale = fmax(fmax(fabs(v1), fabs(v2)), fabs(v3));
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

static bool test_hadamard_property_identity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *ones = nullptr, *out_right = nullptr, *out_left = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ones, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, rows, cols), MAT_OK);

    /* Identity element for Hadamard product is the all-ones matrix J */
    EXPECT_MAT_STATUS(mat_fill(1.0, ones), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.5) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_hadamard(out_right, a, ones), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(out_left, ones, a), MAT_OK);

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
    mat_free(&ones);
    mat_free(&out_right);
    mat_free(&out_left);
    return passed;
}

static bool test_hadamard_property_zero(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *zero = nullptr, *out_right = nullptr, *out_left = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&zero, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_right, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_left, rows, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(99.0, out_right), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-99.0, out_left), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 1.7;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* A (*) 0 == 0 and 0 (*) A == 0 */
    EXPECT_MAT_STATUS(mat_hadamard(out_right, a, zero), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(out_left, zero, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vr = 1.0, vl = 1.0;
            EXPECT_MAT_STATUS(mat_get(&vr, out_right, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vl, out_left, r, c), MAT_OK);

            EXPECT_NEAR(vr, 0.0, fp_tol(0.0));
            EXPECT_NEAR(vl, 0.0, fp_tol(0.0));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&zero);
    mat_free(&out_right);
    mat_free(&out_left);
    return passed;
}

static bool test_hadamard_property_transpose(void) {
    bool passed = true;
    /* A(2x3), B(2x3) -> (A (*) B)^T (3x2) == A^T (*) B^T (3x2) */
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

    EXPECT_MAT_STATUS(mat_hadamard(ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(lhs, ab), MAT_OK);

    EXPECT_MAT_STATUS(mat_transpose(at, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_transpose(bt, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_hadamard(rhs, at, bt), MAT_OK);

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
    mat_free(&b);
    mat_free(&ab);
    mat_free(&at);
    mat_free(&bt);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_hadamard_degenerate_shapes(void) {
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

        EXPECT_MAT_STATUS(mat_hadamard(out, a, b), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.25;
                double vb = ((double)(r + c) + 0.5) * 0.4;
                double expected = va * vb;
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
                EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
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

void run_matrix_hadamard_tests(void) {
    RUN_TEST(test_hadamard_null_out);
    RUN_TEST(test_hadamard_null_a);
    RUN_TEST(test_hadamard_null_b);
    RUN_TEST(test_hadamard_shape_mismatch_out);
    RUN_TEST(test_hadamard_shape_mismatch_a);
    RUN_TEST(test_hadamard_shape_mismatch_b);
    RUN_TEST(test_hadamard_out_of_place);
    RUN_TEST(test_hadamard_in_place_out_eq_a);
    RUN_TEST(test_hadamard_in_place_out_eq_b);
    RUN_TEST(test_hadamard_in_place_same_inputs);
    RUN_TEST(test_hadamard_in_place_all_aliased);
    RUN_TEST(test_hadamard_degenerate_shapes);
    RUN_TEST(test_hadamard_property_commutativity);
    RUN_TEST(test_hadamard_property_associativity);
    RUN_TEST(test_hadamard_property_distributivity_add);
    RUN_TEST(test_hadamard_property_distributivity_sub);
    RUN_TEST(test_hadamard_property_scalar_compatibility);
    RUN_TEST(test_hadamard_property_identity);
    RUN_TEST(test_hadamard_property_zero);
    RUN_TEST(test_hadamard_property_transpose);
}
