#include "dense_test_utils.h"

/* ---------- 1. Inspection getters ---------- */

static bool test_dense_getters_null_and_valid(void) {
    bool passed = true;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 11), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 4, 3, ACT_SIGMOID, rng), DENSE_OK);

    /* Null arguments must return DENSE_ERR_NULL_ARG and leave outputs untouched */
    size_t dim = 99;
    ActivationType act = ACT_IDENTITY;
    const Matrix *m_sentinel = (const Matrix *)&dim;
    const Matrix *m_out = m_sentinel;

    EXPECT_DENSE_STATUS(dense_in_dim(nullptr, layer), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_in_dim(&dim, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_in_dim(nullptr, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(dim == 99);

    EXPECT_DENSE_STATUS(dense_out_dim(nullptr, layer), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_out_dim(&dim, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_out_dim(nullptr, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(dim == 99);

    EXPECT_DENSE_STATUS(dense_activation(nullptr, layer), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_activation(&act, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_activation(nullptr, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(act == ACT_IDENTITY);

    EXPECT_DENSE_STATUS(dense_weights(nullptr, layer), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_weights(&m_out, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_weights(nullptr, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(m_out == m_sentinel);

    EXPECT_DENSE_STATUS(dense_bias(nullptr, layer), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_bias(&m_out, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_bias(nullptr, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(m_out == m_sentinel);

    /* Valid queries */
    size_t in_d = 0, out_d = 0, w_rows = 0, w_cols = 0, b_rows = 0, b_cols = 0;
    const Matrix *w = nullptr, *b = nullptr;

    EXPECT_DENSE_STATUS(dense_in_dim(&in_d, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_out_dim(&out_d, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_activation(&act, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_weights(&w, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_bias(&b, layer), DENSE_OK);

    EXPECT_TRUE(in_d == 4);
    EXPECT_TRUE(out_d == 3);
    EXPECT_TRUE(act == ACT_SIGMOID);
    EXPECT_TRUE(w != nullptr && b != nullptr);

    EXPECT_MAT_STATUS(mat_rows(&w_rows, w), MAT_OK);
    EXPECT_MAT_STATUS(mat_cols(&w_cols, w), MAT_OK);
    EXPECT_MAT_STATUS(mat_rows(&b_rows, b), MAT_OK);
    EXPECT_MAT_STATUS(mat_cols(&b_cols, b), MAT_OK);
    EXPECT_TRUE(w_rows == 4 && w_cols == 3);
    EXPECT_TRUE(b_rows == 1 && b_cols == 3);

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

/* ---------- 2. dense_set_weights & dense_set_bias errors ---------- */

static bool test_dense_set_weights_errors(void) {
    bool passed = true;
    const double init_w[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *w_ok = nullptr, *w_bad_rows = nullptr, *w_bad_cols = nullptr, *w_transposed = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 22), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, ACT_RELU, rng), DENSE_OK);
    EXPECT_MAT_STATUS(mat_create(&w_ok, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(w_ok, init_w, 6), MAT_OK);
    EXPECT_DENSE_STATUS(dense_set_weights(layer, w_ok), DENSE_OK);

    EXPECT_MAT_STATUS(mat_create(&w_bad_rows, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&w_bad_cols, 3, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&w_transposed, 2, 3), MAT_OK);

    /* Null args */
    EXPECT_DENSE_STATUS(dense_set_weights(nullptr, w_ok), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_set_weights(layer, nullptr), DENSE_ERR_NULL_ARG);

    /* Aliasing with internal weights */
    const Matrix *internal_w = nullptr;
    EXPECT_DENSE_STATUS(dense_weights(&internal_w, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_weights(layer, internal_w), DENSE_ERR_ALIASING);

    /* Shape mismatches (rows, cols, transposed) */
    EXPECT_DENSE_STATUS(dense_set_weights(layer, w_bad_rows), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_set_weights(layer, w_bad_cols), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_set_weights(layer, w_transposed), DENSE_ERR_SHAPE_MISMATCH);

    /* Internal weights must remain unchanged */
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, internal_w, r, c), MAT_OK);
            EXPECT_TRUE(val == init_w[r * 2 + c]);
        }
    }

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    mat_free(&w_ok);
    mat_free(&w_bad_rows);
    mat_free(&w_bad_cols);
    mat_free(&w_transposed);
    return passed;
}

static bool test_dense_set_bias_errors(void) {
    bool passed = true;
    const double init_b[3] = { -1.5, 0.25, 2.75 };
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *b_ok = nullptr, *b_bad_rows = nullptr, *b_bad_cols = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 33), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 4, 3, ACT_TANH, rng), DENSE_OK);
    EXPECT_MAT_STATUS(mat_create(&b_ok, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b_ok, init_b, 3), MAT_OK);
    EXPECT_DENSE_STATUS(dense_set_bias(layer, b_ok), DENSE_OK);

    EXPECT_MAT_STATUS(mat_create(&b_bad_rows, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b_bad_cols, 1, 4), MAT_OK);

    /* Null args */
    EXPECT_DENSE_STATUS(dense_set_bias(nullptr, b_ok), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_set_bias(layer, nullptr), DENSE_ERR_NULL_ARG);

    /* Aliasing with internal bias */
    const Matrix *internal_b = nullptr;
    EXPECT_DENSE_STATUS(dense_bias(&internal_b, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_bias(layer, internal_b), DENSE_ERR_ALIASING);

    /* Shape mismatches (rows > 1, cols != out_dim) */
    EXPECT_DENSE_STATUS(dense_set_bias(layer, b_bad_rows), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_set_bias(layer, b_bad_cols), DENSE_ERR_SHAPE_MISMATCH);

    /* Internal bias must remain unchanged */
    for (size_t c = 0; c < 3; c++) {
        double val = 0.0;
        EXPECT_MAT_STATUS(mat_get(&val, internal_b, 0, c), MAT_OK);
        EXPECT_TRUE(val == init_b[c]);
    }

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    mat_free(&b_ok);
    mat_free(&b_bad_rows);
    mat_free(&b_bad_cols);
    return passed;
}

/* ---------- 3. Deep copy & lifetime independence (Option A) ---------- */

static bool test_dense_set_params_deep_copy_and_source_free(void) {
    bool passed = true;
    const double w_vals[6] = { 0.5, -1.0, 2.0, 0.25, -0.75, 1.5 };
    const double b_vals[2] = { 0.1, -0.2 };
    const double x_vals[3] = { 2.0, -4.0, 6.0 };
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *w_src = nullptr, *b_src = nullptr, *x = nullptr, *out = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 44), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, ACT_IDENTITY, rng), DENSE_OK);

    const Matrix *w_before = nullptr, *b_before = nullptr;
    EXPECT_DENSE_STATUS(dense_weights(&w_before, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_bias(&b_before, layer), DENSE_OK);

    EXPECT_MAT_STATUS(mat_create(&w_src, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b_src, 1, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(w_src, w_vals, 6), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b_src, b_vals, 2), MAT_OK);

    EXPECT_DENSE_STATUS(dense_set_weights(layer, w_src), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_bias(layer, b_src), DENSE_OK);

    /* Mutate AND free external source matrices immediately */
    EXPECT_MAT_STATUS(mat_fill(-999.0, w_src), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(999.0, b_src), MAT_OK);
    mat_free(&w_src);
    mat_free(&b_src);
    EXPECT_TRUE(w_src == nullptr && b_src == nullptr);

    /* Borrowed pointers stay identical and retain copied values (ASan checks lifetime) */
    const Matrix *w_after = nullptr, *b_after = nullptr;
    EXPECT_DENSE_STATUS(dense_weights(&w_after, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_bias(&b_after, layer), DENSE_OK);
    EXPECT_TRUE(w_after == w_before);
    EXPECT_TRUE(b_after == b_before);

    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 2; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, w_after, r, c), MAT_OK);
            EXPECT_TRUE(val == w_vals[r * 2 + c]);
        }
    }
    for (size_t c = 0; c < 2; c++) {
        double val = 0.0;
        EXPECT_MAT_STATUS(mat_get(&val, b_after, 0, c), MAT_OK);
        EXPECT_TRUE(val == b_vals[c]);
    }

    /* Forward pass continues to work cleanly after source matrices were freed */
    EXPECT_MAT_STATUS(mat_create(&x, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 1, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(x, x_vals, 3), MAT_OK);
    EXPECT_DENSE_STATUS(dense_forward(out, nullptr, layer, x), DENSE_OK);

    /* col0: 2*0.5 + (-4)*2 + 6*(-0.75) + 0.1 = 1 - 8 - 4.5 + 0.1 = -11.4
     * col1: 2*(-1) + (-4)*0.25 + 6*1.5 - 0.2 = -2 - 1 + 9 - 0.2 = 5.8 */
    double o0 = 0.0, o1 = 0.0;
    EXPECT_MAT_STATUS(mat_get(&o0, out, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&o1, out, 0, 1), MAT_OK);
    EXPECT_NEAR(o0, -11.4, fp_tol(12.0));
    EXPECT_NEAR(o1, 5.8, fp_tol(12.0));

cleanup:
    mat_free(&w_src);
    mat_free(&b_src);
    mat_free(&x);
    mat_free(&out);
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

void run_dense_access_tests(void) {
    RUN_TEST(test_dense_getters_null_and_valid);
    RUN_TEST(test_dense_set_weights_errors);
    RUN_TEST(test_dense_set_bias_errors);
    RUN_TEST(test_dense_set_params_deep_copy_and_source_free);
}
