#include "dense_test_utils.h"
#include "../../test_oom_wrap.h"

/* ---------- 1. Error handling (null, aliasing, shape mismatch) ---------- */

static bool test_dense_forward_null_args(void) {
    bool passed = true;
    const double sentinel = 77.5;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *x = nullptr, *out = nullptr, *z_out = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 10), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, ACT_RELU, rng), DENSE_OK);
    EXPECT_MAT_STATUS(mat_create(&x, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_out, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, z_out), MAT_OK);

    EXPECT_DENSE_STATUS(dense_forward(nullptr, nullptr, layer, x), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_forward(nullptr, z_out, layer, x), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_forward(out, nullptr, nullptr, x), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_forward(out, z_out, nullptr, x), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_forward(out, nullptr, layer, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_forward(out, z_out, layer, nullptr), DENSE_ERR_NULL_ARG);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vo = 0.0, vz = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vo, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vz, z_out, r, c), MAT_OK);
            EXPECT_TRUE(vo == sentinel && vz == sentinel);
        }
    }

cleanup:
    mat_free(&x);
    mat_free(&out);
    mat_free(&z_out);
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

static bool test_dense_forward_aliasing(void) {
    bool passed = true;
    const double sentinel = -33.25;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *x = nullptr, *out = nullptr, *z_out = nullptr;

    /* Square 2x2 layer with 2x2 batch so shape mismatch never masks aliasing */
    EXPECT_RNG_STATUS(rng_create(&rng, 20), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 2, 2, ACT_RELU, rng), DENSE_OK);
    EXPECT_MAT_STATUS(mat_create(&x, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_out, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(1.5, x), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, z_out), MAT_OK);

    const Matrix *w_ptr = nullptr, *b_ptr = nullptr;
    EXPECT_DENSE_STATUS(dense_weights(&w_ptr, layer), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_bias(&b_ptr, layer), DENSE_OK);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wrestrict"
#endif
    /* out aliases x, weights, or bias */
    EXPECT_DENSE_STATUS(dense_forward(x, nullptr, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward(x, z_out, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward((Matrix *)w_ptr, nullptr, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward((Matrix *)b_ptr, nullptr, layer, x), DENSE_ERR_ALIASING);

    /* z_out aliases x, out, weights, or bias */
    EXPECT_DENSE_STATUS(dense_forward(out, x, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward(out, out, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward(out, (Matrix *)w_ptr, layer, x), DENSE_ERR_ALIASING);
    EXPECT_DENSE_STATUS(dense_forward(out, (Matrix *)b_ptr, layer, x), DENSE_ERR_ALIASING);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vx = 0.0, vo = 0.0, vz = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vx, x, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vo, out, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vz, z_out, r, c), MAT_OK);
            EXPECT_TRUE(vx == 1.5);
            EXPECT_TRUE(vo == sentinel);
            EXPECT_TRUE(vz == sentinel);
        }
    }

cleanup:
    mat_free(&x);
    mat_free(&out);
    mat_free(&z_out);
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

static bool test_dense_forward_shape_mismatch(void) {
    bool passed = true;
    const double sentinel = 42.0;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *x_ok = nullptr, *x_bad_cols = nullptr;
    Matrix *out_ok = nullptr, *z_ok = nullptr;
    Matrix *out_bad_rows = nullptr, *out_bad_cols = nullptr;
    Matrix *z_bad_rows = nullptr, *z_bad_cols = nullptr;

    /* Layer: in_dim = 3, out_dim = 2; valid batch: n = 4 */
    EXPECT_RNG_STATUS(rng_create(&rng, 30), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, ACT_TANH, rng), DENSE_OK);

    EXPECT_MAT_STATUS(mat_create(&x_ok, 4, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&x_bad_cols, 4, 5), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_ok, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_ok, 4, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, 4, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_bad_rows, 3, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_bad_cols, 4, 3), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(sentinel, out_ok), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, z_ok), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, z_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, z_bad_cols), MAT_OK);

    /* Inference mode (z_out == nullptr) */
    EXPECT_DENSE_STATUS(dense_forward(out_ok, nullptr, layer, x_bad_cols), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_rows, nullptr, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_cols, nullptr, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);

    /* Training mode: out and z_out shapes differ */
    EXPECT_DENSE_STATUS(dense_forward(out_ok, z_bad_rows, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_ok, z_bad_cols, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_rows, z_ok, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_cols, z_ok, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);

    /* Training mode: out and z_out match each other, but not x / layer */
    EXPECT_DENSE_STATUS(dense_forward(out_ok, z_ok, layer, x_bad_cols), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_rows, z_bad_rows, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);
    EXPECT_DENSE_STATUS(dense_forward(out_bad_cols, z_bad_cols, layer, x_ok), DENSE_ERR_SHAPE_MISMATCH);

    /* Verify sentinel preserved on out_ok and z_ok */
    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 2; c++) {
            double vo = 0.0, vz = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vo, out_ok, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vz, z_ok, r, c), MAT_OK);
            EXPECT_TRUE(vo == sentinel && vz == sentinel);
        }
    }

cleanup:
    mat_free(&x_ok);
    mat_free(&x_bad_cols);
    mat_free(&out_ok);
    mat_free(&z_ok);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    mat_free(&z_bad_rows);
    mat_free(&z_bad_cols);
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

/* ---------- 2. Valid forward pass (all 4 activations, inference & training) ---------- */

static bool test_dense_forward_all_activations(void) {
    bool passed = true;
    const size_t batch = 3, in_dim = 4, out_dim = 2;
    const double x_vals[12] = {
         1.0, -2.0,  0.5,  3.0,
        -1.5,  0.0,  2.0, -1.0,
         0.25, 1.5, -0.75, 0.5,
    };
    const double w_vals[8] = {
         0.5, -0.25,
        -1.0,  0.75,
         0.2,  1.5,
         0.4, -0.5,
    };
    const double b_vals[2] = { 0.3, -0.8 };
    const ActivationType types[4] = { ACT_IDENTITY, ACT_RELU, ACT_SIGMOID, ACT_TANH };

    Rng *rng = nullptr;
    DenseLayer *layer = nullptr;
    Matrix *x = nullptr, *w = nullptr, *b = nullptr;
    Matrix *ref_z = nullptr, *ref_a = nullptr;
    Matrix *out_infer = nullptr, *out_train = nullptr, *z_train = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 123), RNG_OK);
    EXPECT_MAT_STATUS(mat_create(&x, batch, in_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&w, in_dim, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b, 1, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ref_z, batch, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&ref_a, batch, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_infer, batch, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_train, batch, out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_train, batch, out_dim), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(x, x_vals, batch * in_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(w, w_vals, in_dim * out_dim), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b, b_vals, out_dim), MAT_OK);

    /* Reference Z = X * W + b */
    EXPECT_MAT_STATUS(mat_mul(ref_z, x, w), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_row_vec(ref_z, ref_z, b), MAT_OK);

    for (size_t t = 0; t < 4; t++) {
        EXPECT_DENSE_STATUS(dense_create(&layer, in_dim, out_dim, types[t], rng), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_set_weights(layer, w), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_set_bias(layer, b), DENSE_OK);

        /* Pre-dirty output buffers */
        EXPECT_MAT_STATUS(mat_fill(-999.0, out_infer), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(-999.0, out_train), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, z_train), MAT_OK);

        EXPECT_ACT_STATUS(act_forward(ref_a, ref_z, types[t]), ACT_OK);
        EXPECT_DENSE_STATUS(dense_forward(out_infer, nullptr, layer, x), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_forward(out_train, z_train, layer, x), DENSE_OK);

        for (size_t r = 0; r < batch; r++) {
            for (size_t c = 0; c < out_dim; c++) {
                double rz = 0.0, ra = 0.0, gi = 0.0, gt = 0.0, gz = 0.0;
                EXPECT_MAT_STATUS(mat_get(&rz, ref_z, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&ra, ref_a, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gi, out_infer, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gt, out_train, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gz, z_train, r, c), MAT_OK);

                EXPECT_NEAR(gz, rz, fp_tol(fabs(rz) + 10.0));
                EXPECT_NEAR(gt, ra, fp_tol(fabs(ra) + 10.0));
                EXPECT_NEAR(gi, gt, fp_tol(fabs(gt) + 10.0));
            }
        }

        /* Ensure input X and layer params were not mutated */
        const Matrix *lw = nullptr, *lb = nullptr;
        EXPECT_DENSE_STATUS(dense_weights(&lw, layer), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_bias(&lb, layer), DENSE_OK);
        for (size_t r = 0; r < batch; r++) {
            for (size_t c = 0; c < in_dim; c++) {
                double vx = 0.0;
                EXPECT_MAT_STATUS(mat_get(&vx, x, r, c), MAT_OK);
                EXPECT_TRUE(vx == x_vals[r * in_dim + c]);
            }
        }
        for (size_t r = 0; r < in_dim; r++) {
            for (size_t c = 0; c < out_dim; c++) {
                double vw = 0.0;
                EXPECT_MAT_STATUS(mat_get(&vw, lw, r, c), MAT_OK);
                EXPECT_TRUE(vw == w_vals[r * out_dim + c]);
            }
        }
        for (size_t c = 0; c < out_dim; c++) {
            double vb = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vb, lb, 0, c), MAT_OK);
            EXPECT_TRUE(vb == b_vals[c]);
        }

        dense_free(&layer);
    }

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    mat_free(&x);
    mat_free(&w);
    mat_free(&b);
    mat_free(&ref_z);
    mat_free(&ref_a);
    mat_free(&out_infer);
    mat_free(&out_train);
    mat_free(&z_train);
    return passed;
}

/* ---------- 3. Zero-allocation guarantee ---------- */

static bool test_dense_forward_zero_allocations(void) {
    bool passed = true;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;
    Matrix *x = nullptr, *out = nullptr, *z_out = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 456), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 4, 3, ACT_SIGMOID, rng), DENSE_OK);
    EXPECT_MAT_STATUS(mat_create(&x, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_out, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(0.5, x), MAT_OK);

    /* Arm calloc failure: dense_forward must neither fail nor trigger calloc */
    test_oom_fail_next_calloc(true);
    EXPECT_DENSE_STATUS(dense_forward(out, nullptr, layer, x), DENSE_OK);
    EXPECT_TRUE(test_oom_is_armed());

    EXPECT_DENSE_STATUS(dense_forward(out, z_out, layer, x), DENSE_OK);
    EXPECT_TRUE(test_oom_is_armed());

cleanup:
    test_oom_fail_next_calloc(false);
    mat_free(&x);
    mat_free(&out);
    mat_free(&z_out);
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

/* ---------- 4. Degenerate shapes ---------- */

static bool test_dense_forward_degenerate_shapes(void) {
    bool passed = true;
    /* { batch, in_dim, out_dim } */
    const size_t cases[4][3] = {
        { 1, 1, 1 },
        { 4, 1, 1 },
        { 1, 3, 2 },
        { 3, 2, 1 },
    };
    Rng *rng = nullptr;
    DenseLayer *layer = nullptr;
    Matrix *x = nullptr, *out = nullptr, *z_out = nullptr, *ref_z = nullptr, *ref_a = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 789), RNG_OK);

    for (size_t k = 0; k < 4; k++) {
        const size_t batch = cases[k][0];
        const size_t in_dim = cases[k][1];
        const size_t out_dim = cases[k][2];

        EXPECT_DENSE_STATUS(dense_create(&layer, in_dim, out_dim, ACT_TANH, rng), DENSE_OK);
        EXPECT_MAT_STATUS(mat_create(&x, batch, in_dim), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&out, batch, out_dim), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&z_out, batch, out_dim), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&ref_z, batch, out_dim), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&ref_a, batch, out_dim), MAT_OK);

        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(-999.0, z_out), MAT_OK);
        for (size_t r = 0; r < batch; r++) {
            for (size_t c = 0; c < in_dim; c++) {
                EXPECT_MAT_STATUS(mat_set(((double)(r * in_dim + c) - 1.5) * 0.5, x, r, c), MAT_OK);
            }
        }

        const Matrix *w = nullptr, *b = nullptr;
        EXPECT_DENSE_STATUS(dense_weights(&w, layer), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_bias(&b, layer), DENSE_OK);

        EXPECT_MAT_STATUS(mat_mul(ref_z, x, w), MAT_OK);
        EXPECT_MAT_STATUS(mat_add_row_vec(ref_z, ref_z, b), MAT_OK);
        EXPECT_ACT_STATUS(act_forward(ref_a, ref_z, ACT_TANH), ACT_OK);

        EXPECT_DENSE_STATUS(dense_forward(out, z_out, layer, x), DENSE_OK);

        for (size_t r = 0; r < batch; r++) {
            for (size_t c = 0; c < out_dim; c++) {
                double rz = 0.0, ra = 0.0, gz = 0.0, ga = 0.0;
                EXPECT_MAT_STATUS(mat_get(&rz, ref_z, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&ra, ref_a, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gz, z_out, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&ga, out, r, c), MAT_OK);

                EXPECT_NEAR(gz, rz, fp_tol(fabs(rz) + 10.0));
                EXPECT_NEAR(ga, ra, fp_tol(fabs(ra) + 10.0));
            }
        }

        dense_free(&layer);
        mat_free(&x);
        mat_free(&out);
        mat_free(&z_out);
        mat_free(&ref_z);
        mat_free(&ref_a);
    }

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    mat_free(&x);
    mat_free(&out);
    mat_free(&z_out);
    mat_free(&ref_z);
    mat_free(&ref_a);
    return passed;
}

/* ---------- 5. Chaining 2 dense layers (mini-MLP forward) ---------- */

static bool test_dense_forward_two_layer_mlp(void) {
    bool passed = true;
    /* X(2x2) -> Layer1(2->3, ReLU) -> Layer2(3->1, Sigmoid) */
    const double x_vals[4] = {
        1.0, -1.0,
        2.0,  0.5,
    };
    const double w1_vals[6] = {
        1.0, -0.5,  2.0,
       -1.0,  1.0,  0.5,
    };
    const double b1_vals[3] = { -0.5, 0.25, -1.0 };
    const double w2_vals[3] = { 0.5, -1.0, 0.25 };
    const double b2_vals[1] = { 0.1 };

    /* Hand-verified:
     * Row 0: z1 = [1.5, -1.25, 0.5],  a1 = [1.5, 0.0, 0.5]
     *        z2 = 1.5*0.5 + 0*(-1) + 0.5*0.25 + 0.1 = 0.975
     * Row 1: z1 = [1.0, -0.25, 3.25], a1 = [1.0, 0.0, 3.25]
     *        z2 = 1.0*0.5 + 0*(-1) + 3.25*0.25 + 0.1 = 1.4125
     */
    const double expected_z2[2] = { 0.975, 1.4125 };

    Rng *rng = nullptr;
    DenseLayer *l1 = nullptr, *l2 = nullptr;
    Matrix *x = nullptr, *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr;
    Matrix *h = nullptr, *z2 = nullptr, *y = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 999), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&l1, 2, 3, ACT_RELU, rng), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_create(&l2, 3, 1, ACT_SIGMOID, rng), DENSE_OK);

    EXPECT_MAT_STATUS(mat_create(&x, 2, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&w1, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b1, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&w2, 3, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&b2, 1, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&h, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z2, 2, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&y, 2, 1), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(x, x_vals, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(w1, w1_vals, 6), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b1, b1_vals, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(w2, w2_vals, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(b2, b2_vals, 1), MAT_OK);

    EXPECT_DENSE_STATUS(dense_set_weights(l1, w1), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_bias(l1, b1), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_weights(l2, w2), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_set_bias(l2, b2), DENSE_OK);

    EXPECT_DENSE_STATUS(dense_forward(h, nullptr, l1, x), DENSE_OK);
    EXPECT_DENSE_STATUS(dense_forward(y, z2, l2, h), DENSE_OK);

    for (size_t r = 0; r < 2; r++) {
        double got_z = 0.0, got_y = 0.0;
        double exp_y = 1.0 / (1.0 + exp(-expected_z2[r]));
        EXPECT_MAT_STATUS(mat_get(&got_z, z2, r, 0), MAT_OK);
        EXPECT_MAT_STATUS(mat_get(&got_y, y, r, 0), MAT_OK);

        EXPECT_NEAR(got_z, expected_z2[r], fp_tol(10.0));
        EXPECT_NEAR(got_y, exp_y, fp_tol(1.0));
    }

cleanup:
    dense_free(&l1);
    dense_free(&l2);
    rng_free(&rng);
    mat_free(&x);
    mat_free(&w1);
    mat_free(&b1);
    mat_free(&w2);
    mat_free(&b2);
    mat_free(&h);
    mat_free(&z2);
    mat_free(&y);
    return passed;
}

void run_dense_forward_tests(void) {
    RUN_TEST(test_dense_forward_null_args);
    RUN_TEST(test_dense_forward_aliasing);
    RUN_TEST(test_dense_forward_shape_mismatch);
    RUN_TEST(test_dense_forward_all_activations);
    RUN_TEST(test_dense_forward_zero_allocations);
    RUN_TEST(test_dense_forward_degenerate_shapes);
    RUN_TEST(test_dense_forward_two_layer_mlp);
}
