#include "math_test_utils.h"

/* ---------- 1. Null argument tests ---------- */

static bool test_add_row_vec_null_out(void) {
    bool passed = true;
    Matrix *m = nullptr, *row_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, m), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, row_vec), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(nullptr, m, row_vec), MAT_ERR_NULL_ARG);

cleanup:
    mat_free(&m);
    mat_free(&row_vec);
    return passed;
}

static bool test_add_row_vec_null_m(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 7.5;
    Matrix *out = nullptr, *row_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.5, row_vec), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, nullptr, row_vec), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&row_vec);
    return passed;
}

static bool test_add_row_vec_null_row_vec(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = -3.25;
    Matrix *out = nullptr, *m = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, m), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, m, nullptr), MAT_ERR_NULL_ARG);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&m);
    return passed;
}

/* ---------- 2. Shape mismatch tests ---------- */

static bool test_add_row_vec_shape_mismatch_row_vec_cols(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *m = nullptr, *bad_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&bad_vec, 1, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, m), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, bad_vec), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, m, bad_vec), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&m);
    mat_free(&bad_vec);
    return passed;
}

static bool test_add_row_vec_shape_mismatch_row_vec_rows(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double sentinel = 42.0;
    Matrix *out = nullptr, *m = nullptr, *bad_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    /* row_vec has more than 1 row (2x4) */
    EXPECT_MAT_STATUS(mat_create(&bad_vec, 2, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, m), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, bad_vec), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, m, bad_vec), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&out);
    mat_free(&m);
    mat_free(&bad_vec);
    return passed;
}

static bool test_add_row_vec_shape_mismatch_out_and_m(void) {
    bool passed = true;
    const double sentinel = 42.0;
    Matrix *m = nullptr, *row_vec = nullptr;
    Matrix *out_bad_rows = nullptr, *out_bad_cols = nullptr, *m_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, 3, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 4, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, 3, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m_bad_cols, 3, 5), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(1.0, m), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(2.0, row_vec), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.0, m_bad_cols), MAT_OK);

    /* Row mismatch between out (4x4) and m (3x4) */
    EXPECT_MAT_STATUS(mat_add_row_vec(out_bad_rows, m, row_vec), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch between out (3x5) and m (3x4) */
    EXPECT_MAT_STATUS(mat_add_row_vec(out_bad_cols, m, row_vec), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 5; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_cols, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

    /* Column mismatch between m (3x5) and out/row_vec (4 cols) */
    EXPECT_MAT_STATUS(mat_fill(sentinel, m), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_row_vec(m, m_bad_cols, row_vec), MAT_ERR_SHAPE_MISMATCH);
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, m, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&m);
    mat_free(&row_vec);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    mat_free(&m_bad_cols);
    return passed;
}

/* ---------- 3. Valid cases ---------- */

static bool test_add_row_vec_out_of_place(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double m_vals[12] = {
         1.0, -2.5,  0.1,  3.25,
        -4.0,  5.0,  0.2, -6.5,
         0.0,  1.25, 0.3, -0.75,
    };
    const double vec_vals[4] = { 0.5, -1.5, 0.2, 2.0 };
    Matrix *out = nullptr, *m = nullptr, *row_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(-99.0, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(m, m_vals, rows * cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(row_vec, vec_vals, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, m, row_vec), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vm = m_vals[r * cols + c];
            double vv = vec_vals[c];
            double got_out = 0.0, got_m = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_out, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&got_m, m, r, c), MAT_OK);

            EXPECT_NEAR(got_out, vm + vv, fp_tol(fmax(fabs(vm), fabs(vv))));
            EXPECT_TRUE(got_m == vm);
        }
    }
    for (size_t c = 0; c < cols; c++) {
        double got_vec = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got_vec, row_vec, 0, c), MAT_OK);
        EXPECT_TRUE(got_vec == vec_vals[c]);
    }

cleanup:
    mat_free(&out);
    mat_free(&m);
    mat_free(&row_vec);
    return passed;
}

static bool test_add_row_vec_in_place(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double m_vals[12] = {
         0.1,  0.2,  0.3,  0.4,
        -1.5,  2.5, -3.5,  4.5,
        10.0, -5.0,  0.0,  1.0 / 3.0,
    };
    const double vec_vals[4] = { -0.1, 1.0 / 3.0, -0.3, 0.25 };
    Matrix *m = nullptr, *row_vec = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(m, m_vals, rows * cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(row_vec, vec_vals, cols), MAT_OK);

    /* In-place: out == m */
    EXPECT_MAT_STATUS(mat_add_row_vec(m, m, row_vec), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double vm = m_vals[r * cols + c];
            double vv = vec_vals[c];
            double got_m = 0.0;

            EXPECT_MAT_STATUS(mat_get(&got_m, m, r, c), MAT_OK);
            EXPECT_NEAR(got_m, vm + vv, fp_tol(fmax(fabs(vm), fabs(vv))));
        }
    }
    for (size_t c = 0; c < cols; c++) {
        double got_vec = 0.0;
        EXPECT_MAT_STATUS(mat_get(&got_vec, row_vec, 0, c), MAT_OK);
        EXPECT_TRUE(got_vec == vec_vals[c]);
    }

cleanup:
    mat_free(&m);
    mat_free(&row_vec);
    return passed;
}

static bool test_add_row_vec_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    Matrix *out = nullptr, *m = nullptr, *row_vec = nullptr;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];

        EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&row_vec, 1, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);

        for (size_t c = 0; c < cols; c++) {
            double vv = ((double)c + 0.5) * 0.4;
            EXPECT_MAT_STATUS(mat_set(vv, row_vec, 0, c), MAT_OK);
        }
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vm = ((double)(r * cols + c) - 1.5) * 0.25;
                EXPECT_MAT_STATUS(mat_set(vm, m, r, c), MAT_OK);
            }
        }

        EXPECT_MAT_STATUS(mat_add_row_vec(out, m, row_vec), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vm = ((double)(r * cols + c) - 1.5) * 0.25;
                double vv = ((double)c + 0.5) * 0.4;
                double got = 0.0;
                EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
                EXPECT_NEAR(got, vm + vv, fp_tol(fmax(fabs(vm), fabs(vv))));
            }
        }

        mat_free(&out);
        mat_free(&m);
        mat_free(&row_vec);
    }

cleanup:
    mat_free(&out);
    mat_free(&m);
    mat_free(&row_vec);
    return passed;
}

/* ---------- 4. Algebraic properties ---------- */

static bool test_add_row_vec_property_zero_identity(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double m_vals[12] = {
         1.5, -2.0,  0.0,  4.25,
        -3.5,  0.5,  7.0, -1.75,
         2.0,  6.5, -8.25, 0.125,
    };
    Matrix *m = nullptr, *zero_vec = nullptr, *out = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&zero_vec, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(m, m_vals, rows * cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_add_row_vec(out, m, zero_vec), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double got = 0.0;
            EXPECT_MAT_STATUS(mat_get(&got, out, r, c), MAT_OK);
            EXPECT_TRUE(got == m_vals[r * cols + c]);
        }
    }

cleanup:
    mat_free(&m);
    mat_free(&zero_vec);
    mat_free(&out);
    return passed;
}

static bool test_add_row_vec_property_equivalent_to_mat_add(void) {
    bool passed = true;
    const size_t rows = 3, cols = 4;
    const double m_vals[12] = {
         0.1, -1.2,  3.4, -5.6,
         7.8,  0.2, -2.3,  4.5,
        -6.7,  8.9,  0.3, -0.4,
    };
    const double vec_vals[4] = { 1.25, -0.75, 2.5, -3.125 };
    Matrix *m = nullptr, *row_vec = nullptr, *repeated = nullptr;
    Matrix *out_bcast = nullptr, *out_add = nullptr;

    EXPECT_MAT_STATUS(mat_create(&m, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&row_vec, 1, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&repeated, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bcast, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_add, rows, cols), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(m, m_vals, rows * cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(row_vec, vec_vals, cols), MAT_OK);
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            EXPECT_MAT_STATUS(mat_set(vec_vals[c], repeated, r, c), MAT_OK);
        }
    }

    EXPECT_MAT_STATUS(mat_add_row_vec(out_bcast, m, row_vec), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(out_add, m, repeated), MAT_OK);

    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double v1 = 0.0, v2 = 0.0;
            EXPECT_MAT_STATUS(mat_get(&v1, out_bcast, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&v2, out_add, r, c), MAT_OK);
            EXPECT_NEAR(v1, v2, fp_tol(fmax(fabs(v1), fabs(v2))));
        }
    }

cleanup:
    mat_free(&m);
    mat_free(&row_vec);
    mat_free(&repeated);
    mat_free(&out_bcast);
    mat_free(&out_add);
    return passed;
}

void run_matrix_add_row_vec_tests(void) {
    RUN_TEST(test_add_row_vec_null_out);
    RUN_TEST(test_add_row_vec_null_m);
    RUN_TEST(test_add_row_vec_null_row_vec);
    RUN_TEST(test_add_row_vec_shape_mismatch_row_vec_cols);
    RUN_TEST(test_add_row_vec_shape_mismatch_row_vec_rows);
    RUN_TEST(test_add_row_vec_shape_mismatch_out_and_m);
    RUN_TEST(test_add_row_vec_out_of_place);
    RUN_TEST(test_add_row_vec_in_place);
    RUN_TEST(test_add_row_vec_degenerate_shapes);
    RUN_TEST(test_add_row_vec_property_zero_identity);
    RUN_TEST(test_add_row_vec_property_equivalent_to_mat_add);
}
