#include "math_test_utils.h"

/* ---------- 1. Null argument test ---------- */

static bool test_add_scalar_null_matrix(void) {
    bool passed = true;

    EXPECT_MAT_STATUS(mat_add_scalar(nullptr, 2.5), MAT_ERR_NULL_ARG);

cleanup:
    return passed;
}

/* ---------- 2. Non-finite scalar tests ---------- */

static bool test_add_scalar_nan_val(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, m), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_scalar(m, nan("")), MAT_ERR_INF_OR_NAN);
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

static bool test_add_scalar_inf_val(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, m), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_scalar(m, INFINITY), MAT_ERR_INF_OR_NAN);
    EXPECT_MAT_STATUS(mat_add_scalar(m, -INFINITY), MAT_ERR_INF_OR_NAN);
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

static bool test_add_scalar_valid(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double scalar = -1.3;
    Matrix *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            EXPECT_MAT_STATUS(mat_set(va, m, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add_scalar(m, scalar), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1;
            double got = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
            EXPECT_NEAR(got, va + scalar, fp_tol(fmax(fabs(va), fabs(scalar))));
        }
    }

cleanup:
    mat_free(&m);
    return passed;
}

/* ---------- 4. Properties (analogous to matrix addition A + fill(val)) ---------- */

static bool test_add_scalar_property_equivalent_to_mat_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double val = 0.2 + (1.0 / 3.0);
    Matrix *a = nullptr, *b = nullptr, *lhs = nullptr, *rhs_ab = nullptr, *rhs_ba = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs_ab, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs_ba, rows, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(val, b), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.1 - (1.0 / 7.0);
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* mat_add_scalar(A, val) == A + B == B + A, where B is filled with val */
    EXPECT_MAT_STATUS(mat_copy(lhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(lhs, val), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs_ab, a, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(rhs_ba, b, a), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vlhs = 0.0, vab = 0.0, vba = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vab, rhs_ab, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vba, rhs_ba, r, c), MAT_OK);

            double tol = fp_tol(fmax(fabs(va), fabs(val)));
            EXPECT_NEAR(vlhs, vab, tol);
            EXPECT_NEAR(vlhs, vba, tol);
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&b);
    mat_free(&lhs);
    mat_free(&rhs_ab);
    mat_free(&rhs_ba);
    return passed;
}

static bool test_add_scalar_property_commutativity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s1 = 0.1 + (1.0 / 3.0);
    const double s2 = -0.2 - (1.0 / 7.0);
    Matrix *a = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 4.0) * 0.25;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* (A + s1) + s2 == (A + s2) + s1 */
    EXPECT_MAT_STATUS(mat_copy(lhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(lhs, s1), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(lhs, s2), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(rhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(rhs, s2), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(rhs, s1), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fmax(fabs(va), fabs(s1)), fabs(s2));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_add_scalar_property_associativity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s1 = 1e6;
    const double s2 = -(1e6 - 0.2);
    Matrix *a = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) + 1.0) * 0.1;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* (A + s1) + s2 == A + (s1 + s2) */
    EXPECT_MAT_STATUS(mat_copy(lhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(lhs, s1), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(lhs, s2), MAT_OK);

    EXPECT_MAT_STATUS(mat_copy(rhs, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(rhs, s1 + s2), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, vlhs = 0.0, vrhs = 0.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vlhs, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vrhs, rhs, r, c), MAT_OK);

            double scale = fmax(fmax(fabs(va), fabs(s1)), fabs(s2));
            EXPECT_NEAR(vlhs, vrhs, fp_tol(scale));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_add_scalar_property_identity(void) {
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

    /* A + 0.0 == A */
    EXPECT_MAT_STATUS(mat_copy(out, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(out, 0.0), MAT_OK);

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

static bool test_add_scalar_property_inverse(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double s = 1.0 / 3.0 + 0.2;
    Matrix *a = nullptr, *out = nullptr, *const_mat = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&const_mat, rows, cols), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = ((double)(r * cols + c) - 5.0) * 0.7;
            EXPECT_MAT_STATUS(mat_set(va, a, r, c), MAT_OK);
        }
    }

    /* (A + s) + (-s) == A */
    EXPECT_MAT_STATUS(mat_copy(out, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(out, s), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(out, -s), MAT_OK);

    /* B + (-s) == 0, where B is filled with s */
    EXPECT_MAT_STATUS(mat_fill(s, const_mat), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(const_mat, -s), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double va = 0.0, got_out = 0.0, got_zero = 1.0;
            EXPECT_MAT_STATUS(mat_get(&va, a, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_zero, const_mat, r, c), MAT_OK);

            EXPECT_NEAR(got_out, va, fp_tol(fmax(fabs(va), fabs(s))));
            EXPECT_NEAR(got_zero, 0.0, fp_tol(fabs(s)));
        }
    }

cleanup:
    mat_free(&a);
    mat_free(&out);
    mat_free(&const_mat);
    return passed;
}

static bool test_add_scalar_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    const double scalar = 2.75;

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

        EXPECT_MAT_STATUS(mat_add_scalar(m, scalar), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double va = ((double)(r * cols + c) - 1.5) * 0.3;
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, m, r, c), MAT_OK);
                EXPECT_NEAR(got, va + scalar, fp_tol(fmax(fabs(va), fabs(scalar))));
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

void run_matrix_add_scalar_tests(void) {
    RUN_TEST(test_add_scalar_null_matrix);
    RUN_TEST(test_add_scalar_nan_val);
    RUN_TEST(test_add_scalar_inf_val);
    RUN_TEST(test_add_scalar_valid);
    RUN_TEST(test_add_scalar_degenerate_shapes);
    RUN_TEST(test_add_scalar_property_equivalent_to_mat_add);
    RUN_TEST(test_add_scalar_property_commutativity);
    RUN_TEST(test_add_scalar_property_associativity);
    RUN_TEST(test_add_scalar_property_identity);
    RUN_TEST(test_add_scalar_property_inverse);
}
