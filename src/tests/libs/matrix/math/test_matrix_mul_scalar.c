#include "math_test_utils.h"

/* ---------- 1. Null argument test ---------- */

static bool test_mul_scalar_null_matrix(void) {
    bool passed = true;

    EXPECT_MAT_STATUS(mat_mul_scalar(nullptr, 2.5), MAT_ERR_NULL_ARG);

cleanup:
    return passed;
}

/* ---------- 2. Non-finite scalar tests ---------- */

static bool test_mul_scalar_nan_val(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, m), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul_scalar(m, nan("")), MAT_ERR_INF_OR_NAN);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_mul_scalar_inf_val(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, m), MAT_OK);

    EXPECT_MAT_STATUS(mat_mul_scalar(m, INFINITY), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_mul_scalar(m, -INFINITY), MAT_ERR_INF_OR_NAN);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

/* ---------- 3. Valid case ---------- */

static bool test_mul_scalar_valid(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double scalar = -1.5;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            EXPECT_MAT_STATUS(mat_set(va, m, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_mul_scalar(m, scalar), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            double expected = va * scalar;
            double got = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
            EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

/* ---------- 4. Mathematical properties ---------- */

static bool test_mul_scalar_property_mixed_associativity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s1 = 0.1;
    const double s2 = 1.0 / 3.0;
    Matrix *a = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.7;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* lhs = s1 * (s2 * A) */
    EXPECT_MAT_STATUS(mat_copy(lhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(lhs, s2), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(lhs, s1), MAT_OK);

    /* rhs = (s1 * s2) * A */
    EXPECT_MAT_STATUS(mat_copy(rhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(rhs, s1 * s2), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fabs(va), fabs(s1 * s2 * va));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_scalar_property_identity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *a = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.5) * (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* 1.0 * A == A */
    EXPECT_MAT_STATUS(mat_copy(out, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(out, 1.0), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);

            EXPECT_NEAR(got, va, fp_tol(fabs(va)));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&out);
    return passed;
}

static bool test_mul_scalar_property_zero(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 1.25;
            EXPECT_MAT_STATUS(mat_set(va, m, r, c), MAT_OK);
        }
    }

    /* 0.0 * A == 0 */
    EXPECT_MAT_STATUS(mat_mul_scalar(m, 0.0), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double got = 1.0;
            EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
            EXPECT_NEAR(got, 0.0, fp_tol(0.0));
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

static bool test_mul_scalar_property_distributivity_over_matrix_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s = -2.3;
    Matrix *a = nullptr, *b = nullptr;
    Matrix *lhs = nullptr, *sa = nullptr, *sb = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sa, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sb, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1 + (1.0 / 3.0);
            double vb = ((double)(c * rows + r) - 3.0) * 0.2 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_set(vb, b, r, c), MAT_OK);
        }
    }

    /* lhs = s * (A + B) */
    EXPECT_MAT_STATUS(mat_add(lhs, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(lhs, s), MAT_OK);

    /* rhs = (s * A) + (s * B) */
    EXPECT_MAT_STATUS(mat_copy(sa, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sa, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(sb, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sb, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, sa, sb), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vb = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vb, b, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fabs(s * va), fabs(s * vb));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&lhs);
    mat_free(&sa);
    mat_free(&sb);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_scalar_property_distributivity_over_scalar_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s1 = 1e6;
    const double s2 = -(1e6 - 0.1);
    Matrix *a = nullptr;
    Matrix *lhs = nullptr, *s1a = nullptr, *s2a = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&s1a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&s2a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 4.5) * 0.2 + (1.0 / 3.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* lhs = (s1 + s2) * A */
    EXPECT_MAT_STATUS(mat_copy(lhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(lhs, s1 + s2), MAT_OK);

    /* rhs = (s1 * A) + (s2 * A) */
    EXPECT_MAT_STATUS(mat_copy(s1a, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(s1a, s1), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(s2a, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(s2a, s2), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs, s1a, s2a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fabs(s1 * va), fabs(s2 * va));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&lhs);
    mat_free(&s1a);
    mat_free(&s2a);
    mat_free(&rhs);
    return passed;
}

static bool test_mul_scalar_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    const double scalar = -2.5;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];
        Matrix *m = nullptr;

        EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.3;
                EXPECT_MAT_STATUS(mat_set(va, m, r, c), MAT_OK);
            }
        }

        EXPECT_MAT_STATUS(mat_mul_scalar(m, scalar), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.3;
                double expected = va * scalar;
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
                EXPECT_NEAR(got, expected, fp_tol(fabs(expected)));
            }
        }

        mat_free(&m);
        continue;

cleanup:
        mat_free(&m);
        return passed;
    }

    return passed;
}

void run_matrix_mul_scalar_tests(void) {
    RUN_TEST(test_mul_scalar_null_matrix);
    RUN_TEST(test_mul_scalar_nan_val);
    RUN_TEST(test_mul_scalar_inf_val);
    RUN_TEST(test_mul_scalar_valid);
    RUN_TEST(test_mul_scalar_degenerate_shapes);
    RUN_TEST(test_mul_scalar_property_mixed_associativity);
    RUN_TEST(test_mul_scalar_property_identity);
    RUN_TEST(test_mul_scalar_property_zero);
    RUN_TEST(test_mul_scalar_property_distributivity_over_matrix_add);
    RUN_TEST(test_mul_scalar_property_distributivity_over_scalar_add);
}
