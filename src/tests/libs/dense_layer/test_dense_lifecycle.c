#include <stdint.h>
#include <string.h>
#include "dense_test_utils.h"
#include "../../test_oom_wrap.h"

/* ---------- 1. Status strings ---------- */

static bool test_dense_status_str(void) {
    bool passed = true;
    const DenseStatus all_statuses[] = {
        DENSE_OK,
        DENSE_ERR_NULL_ARG,
        DENSE_ERR_NOT_NULL_LAYER,
        DENSE_ERR_INVALID_DIM,
        DENSE_ERR_INVALID_ACTIVATION,
        DENSE_ERR_OOM,
        DENSE_ERR_OVERFLOW,
        DENSE_ERR_INTERNAL,
        DENSE_ERR_ALIASING,
        DENSE_ERR_SHAPE_MISMATCH,
    };
    const size_t count = sizeof(all_statuses) / sizeof(all_statuses[0]);

    const char *unknown_neg = dense_status_str((DenseStatus)-1);
    const char *unknown_pos = dense_status_str((DenseStatus)999);
    EXPECT_TRUE(unknown_neg != nullptr);
    EXPECT_TRUE(unknown_neg[0] != '\0');
    EXPECT_TRUE(strcmp(unknown_neg, unknown_pos) == 0);

    for (size_t i = 0; i < count; i++) {
        const char *msg = dense_status_str(all_statuses[i]);
        EXPECT_TRUE(msg != nullptr);
        EXPECT_TRUE(msg[0] != '\0');
        EXPECT_TRUE(strcmp(msg, unknown_neg) != 0);

        for (size_t j = i + 1; j < count; j++) {
            const char *other = dense_status_str(all_statuses[j]);
            EXPECT_TRUE(strcmp(msg, other) != 0);
        }
    }

cleanup:
    return passed;
}

/* ---------- 2. dense_create validation & error handling ---------- */

static bool test_dense_create_arg_errors_and_rng_unchanged(void) {
    bool passed = true;
    DenseLayer *layer = nullptr, *existing = nullptr;
    Rng *rng = nullptr, *twin = nullptr, *rng_init = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 42), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 42), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&rng_init, 100), RNG_OK);

    /* Null arguments (precedence over invalid activation / dim) */
    EXPECT_DENSE_STATUS(dense_create(nullptr, 3, 2, ACT_RELU, rng), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_create(nullptr, 0, 0, (ActivationType)-1, rng), DENSE_ERR_NULL_ARG);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, ACT_RELU, nullptr), DENSE_ERR_NULL_ARG);
    EXPECT_TRUE(layer == nullptr);

    /* Non-null handle (precedence over invalid activation / dim) */
    EXPECT_DENSE_STATUS(dense_create(&existing, 2, 2, ACT_IDENTITY, rng_init), DENSE_OK);
    DenseLayer *orig = existing;
    EXPECT_DENSE_STATUS(dense_create(&existing, 0, 0, (ActivationType)-1, rng), DENSE_ERR_NOT_NULL_LAYER);
    EXPECT_TRUE(existing == orig);

    /* Invalid activation type (precedence over invalid dim) */
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, (ActivationType)-1, rng), DENSE_ERR_INVALID_ACTIVATION);
    EXPECT_TRUE(layer == nullptr);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 2, (ActivationType)4, rng), DENSE_ERR_INVALID_ACTIVATION);
    EXPECT_TRUE(layer == nullptr);
    EXPECT_DENSE_STATUS(dense_create(&layer, 0, 0, (ActivationType)999, rng), DENSE_ERR_INVALID_ACTIVATION);
    EXPECT_TRUE(layer == nullptr);

    /* Zero dimensions */
    EXPECT_DENSE_STATUS(dense_create(&layer, 0, 2, ACT_RELU, rng), DENSE_ERR_INVALID_DIM);
    EXPECT_TRUE(layer == nullptr);
    EXPECT_DENSE_STATUS(dense_create(&layer, 3, 0, ACT_RELU, rng), DENSE_ERR_INVALID_DIM);
    EXPECT_TRUE(layer == nullptr);
    EXPECT_DENSE_STATUS(dense_create(&layer, 0, 0, ACT_RELU, rng), DENSE_ERR_INVALID_DIM);
    EXPECT_TRUE(layer == nullptr);

    /* None of the errors above may advance rng */
    uint64_t u_r = 0, u_t = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_r, rng), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_t, twin), RNG_OK);
    EXPECT_TRUE(u_r == u_t);

cleanup:
    dense_free(&layer);
    dense_free(&existing);
    rng_free(&rng);
    rng_free(&twin);
    rng_free(&rng_init);
    return passed;
}

static bool test_dense_create_overflow(void) {
    bool passed = true;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 77), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 77), RNG_OK);

    /* 1st ckd_mul: in_dim * out_dim */
    EXPECT_DENSE_STATUS(dense_create(&layer, SIZE_MAX, 2, ACT_RELU, rng), DENSE_ERR_OVERFLOW);
    EXPECT_TRUE(layer == nullptr);

    /* 2nd ckd_mul: count * sizeof(double) */
    EXPECT_DENSE_STATUS(
        dense_create(&layer, (SIZE_MAX / sizeof(double)) + 1, 1, ACT_RELU, rng),
        DENSE_ERR_OVERFLOW
    );
    EXPECT_TRUE(layer == nullptr);

    /* Internal mat_create overflow: sizeof(struct Matrix) + data_bytes (must also clean up tmp) */
    EXPECT_DENSE_STATUS(
        dense_create(&layer, SIZE_MAX / sizeof(double), 1, ACT_RELU, rng),
        DENSE_ERR_OVERFLOW
    );
    EXPECT_TRUE(layer == nullptr);

    /* RNG must not have been advanced */
    uint64_t u_r = 0, u_t = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_r, rng), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_t, twin), RNG_OK);
    EXPECT_TRUE(u_r == u_t);

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    rng_free(&twin);
    return passed;
}

static bool test_dense_create_oom_all_allocations(void) {
    bool passed = true;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&rng, 88), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 88), RNG_OK);

    /* dense_create performs 4 calloc calls: tmp, weights, bias, and temporary buf */
    for (size_t skip = 0; skip < 4; skip++) {
        test_oom_fail_after(skip);
        EXPECT_DENSE_STATUS(dense_create(&layer, 4, 3, ACT_RELU, rng), DENSE_ERR_OOM);
        EXPECT_TRUE(layer == nullptr);
        EXPECT_TRUE(!test_oom_is_armed());
    }

    /* RNG must remain untouched across all partial OOM failures */
    uint64_t u_r = 0, u_t = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_r, rng), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_t, twin), RNG_OK);
    EXPECT_TRUE(u_r == u_t);

cleanup:
    test_oom_fail_next_calloc(false);
    dense_free(&layer);
    rng_free(&rng);
    rng_free(&twin);
    return passed;
}

/* ---------- 3. Initialization (He / Xavier), zero bias & determinism ---------- */

static bool test_dense_create_initialization_and_determinism(void) {
    bool passed = true;
    const size_t in_dim = 5, out_dim = 3;
    const size_t count = in_dim * out_dim;
    const ActivationType types[4] = { ACT_IDENTITY, ACT_RELU, ACT_SIGMOID, ACT_TANH };
    double expected_w[15];
    DenseLayer *l1 = nullptr, *l2 = nullptr;
    Rng *r1 = nullptr, *r2 = nullptr, *r_ref = nullptr;

    for (size_t t = 0; t < 4; t++) {
        const uint64_t seed = 1000 + t;
        EXPECT_RNG_STATUS(rng_create(&r1, seed), RNG_OK);
        EXPECT_RNG_STATUS(rng_create(&r2, seed), RNG_OK);
        EXPECT_RNG_STATUS(rng_create(&r_ref, seed), RNG_OK);

        EXPECT_DENSE_STATUS(dense_create(&l1, in_dim, out_dim, types[t], r1), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_create(&l2, in_dim, out_dim, types[t], r2), DENSE_OK);
        EXPECT_TRUE(l1 != nullptr && l2 != nullptr);

        double expected_std = (types[t] == ACT_RELU)
            ? sqrt(2.0 / (double)in_dim)
            : sqrt(2.0 / ((double)in_dim + (double)out_dim));
        EXPECT_RNG_STATUS(rng_fill_normal(expected_w, r_ref, count, 0.0, expected_std), RNG_OK);

        const Matrix *w1 = nullptr, *w2 = nullptr, *b1 = nullptr;
        EXPECT_DENSE_STATUS(dense_weights(&w1, l1), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_weights(&w2, l2), DENSE_OK);
        EXPECT_DENSE_STATUS(dense_bias(&b1, l1), DENSE_OK);

        for (size_t r = 0; r < in_dim; r++) {
            for (size_t c = 0; c < out_dim; c++) {
                double v1 = 0.0, v2 = 0.0;
                EXPECT_MAT_STATUS(mat_get(&v1, w1, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&v2, w2, r, c), MAT_OK);
                EXPECT_TRUE(v1 == expected_w[r * out_dim + c]);
                EXPECT_TRUE(v1 == v2);
            }
        }

        /* Bias must be zero-initialized */
        for (size_t c = 0; c < out_dim; c++) {
            double vb = 1.0;
            EXPECT_MAT_STATUS(mat_get(&vb, b1, 0, c), MAT_OK);
            EXPECT_TRUE(vb == 0.0);
        }

        /* RNG states stay synchronized */
        uint64_t u1 = 0, u_ref = 0;
        EXPECT_RNG_STATUS(rng_u64(&u1, r1), RNG_OK);
        EXPECT_RNG_STATUS(rng_u64(&u_ref, r_ref), RNG_OK);
        EXPECT_TRUE(u1 == u_ref);

        dense_free(&l1);
        dense_free(&l2);
        rng_free(&r1);
        rng_free(&r2);
        rng_free(&r_ref);
    }

cleanup:
    dense_free(&l1);
    dense_free(&l2);
    rng_free(&r1);
    rng_free(&r2);
    rng_free(&r_ref);
    return passed;
}

/* ---------- 4. dense_free ---------- */

static bool test_dense_free_null_and_double_free(void) {
    bool passed = true;
    DenseLayer *layer = nullptr;
    Rng *rng = nullptr;

    dense_free(nullptr);
    dense_free(&layer);
    EXPECT_TRUE(layer == nullptr);

    EXPECT_RNG_STATUS(rng_create(&rng, 55), RNG_OK);
    EXPECT_DENSE_STATUS(dense_create(&layer, 2, 3, ACT_TANH, rng), DENSE_OK);
    EXPECT_TRUE(layer != nullptr);

    dense_free(&layer);
    EXPECT_TRUE(layer == nullptr);
    dense_free(&layer);
    EXPECT_TRUE(layer == nullptr);

cleanup:
    dense_free(&layer);
    rng_free(&rng);
    return passed;
}

void run_dense_lifecycle_tests(void) {
    RUN_TEST(test_dense_status_str);
    RUN_TEST(test_dense_create_arg_errors_and_rng_unchanged);
    RUN_TEST(test_dense_create_overflow);
    RUN_TEST(test_dense_create_oom_all_allocations);
    RUN_TEST(test_dense_create_initialization_and_determinism);
    RUN_TEST(test_dense_free_null_and_double_free);
}
