#include <float.h>
#include <math.h>
#include <stdint.h>
#include "rng_test_utils.h"

/* ---------- 1. rng_fill_uniform ---------- */

static bool test_rng_fill_uniform_errors(void) {
    bool passed = true;
    const double sentinel = -77.5;
    double buf[4] = { sentinel, sentinel, sentinel, sentinel };
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 101), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 101), RNG_OK);

    /* Null arguments (including len == 0) */
    EXPECT_RNG_STATUS(rng_fill_uniform(nullptr, r, 4, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_uniform(nullptr, r, 0, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, nullptr, 4, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, nullptr, 0, 0.0, 1.0), RNG_ERR_NULL_ARG);

    /* NaN / Inf bounds (including len == 0) */
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 0, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, 0.0, nan("")), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, -INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, 0.0, INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, 0.0, -INFINITY), RNG_ERR_NAN_OR_INF);

    /* Invalid range (including len == 0 and span overflow) */
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, 2.0, 2.0), RNG_ERR_INVALID_RANGE);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 0, 2.0, 2.0), RNG_ERR_INVALID_RANGE);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, 5.0, 2.0), RNG_ERR_INVALID_RANGE);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 4, -DBL_MAX, DBL_MAX), RNG_ERR_INVALID_RANGE);
    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 0, -DBL_MAX, DBL_MAX), RNG_ERR_INVALID_RANGE);

    /* Buffer and RNG state must remain completely untouched */
    for (size_t i = 0; i < 4; i++) {
        EXPECT_TRUE(buf[i] == sentinel);
    }
    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_fill_uniform_zero_len_noop(void) {
    bool passed = true;
    const double sentinel = 12.25;
    double buf[2] = { sentinel, sentinel };
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 202), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 202), RNG_OK);

    EXPECT_RNG_STATUS(rng_fill_uniform(buf, r, 0, -1.0, 1.0), RNG_OK);
    EXPECT_TRUE(buf[0] == sentinel && buf[1] == sentinel);

    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_fill_uniform_matches_scalar(void) {
    bool passed = true;
    const size_t lengths[2] = { 1, 16 };
    const double low = -3.5, high = 4.5;
    double buf[16];
    Rng *r_fill = nullptr, *r_scalar = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r_fill, 303), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_scalar, 303), RNG_OK);

    for (size_t k = 0; k < 2; k++) {
        const size_t len = lengths[k];
        for (size_t i = 0; i < 16; i++) {
            buf[i] = 999.0;
        }

        EXPECT_RNG_STATUS(rng_fill_uniform(buf, r_fill, len, low, high), RNG_OK);
        for (size_t i = 0; i < len; i++) {
            double expected = 0.0;
            EXPECT_RNG_STATUS(rng_uniform_range(&expected, r_scalar, low, high), RNG_OK);
            EXPECT_TRUE(isfinite(buf[i]));
            EXPECT_TRUE(buf[i] >= low && buf[i] < high);
            EXPECT_TRUE(buf[i] == expected);
        }
        /* Elements past len must remain untouched */
        for (size_t i = len; i < 16; i++) {
            EXPECT_TRUE(buf[i] == 999.0);
        }
    }

    uint64_t u_fill = 0, u_scalar = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_fill, r_fill), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_scalar, r_scalar), RNG_OK);
    EXPECT_TRUE(u_fill == u_scalar);

cleanup:
    rng_free(&r_fill);
    rng_free(&r_scalar);
    return passed;
}

/* ---------- 2. rng_fill_normal ---------- */

static bool test_rng_fill_normal_errors(void) {
    bool passed = true;
    const double sentinel = 88.5;
    double buf[4] = { sentinel, sentinel, sentinel, sentinel };
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 404), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 404), RNG_OK);

    /* Draw once so both RNGs hold a cached Marsaglia polar spare */
    double z1_r = 0.0, z1_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z1_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z1_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z1_r == z1_t);

    /* Null arguments (including len == 0) */
    EXPECT_RNG_STATUS(rng_fill_normal(nullptr, r, 4, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_normal(nullptr, r, 0, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, nullptr, 4, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, nullptr, 0, 0.0, 1.0), RNG_ERR_NULL_ARG);

    /* NaN / Inf parameters (including len == 0) */
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 0, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, -INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, 0.0, nan("")), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, 0.0, INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, 0.0, -INFINITY), RNG_ERR_NAN_OR_INF);

    /* Negative std (including len == 0) */
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, 0.0, -1.0), RNG_ERR_INVALID_STD);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 0, 0.0, -1.0), RNG_ERR_INVALID_STD);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 4, 2.0, -1e-12), RNG_ERR_INVALID_STD);

    /* Buffer, cached spare, and RNG state must remain completely untouched */
    for (size_t i = 0; i < 4; i++) {
        EXPECT_TRUE(buf[i] == sentinel);
    }
    double z2_r = 0.0, z2_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z2_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z2_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z2_r == z2_t);

    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_fill_normal_zero_len_and_zero_std(void) {
    bool passed = true;
    const double sentinel = -55.0;
    double buf[5] = { sentinel, sentinel, sentinel, sentinel, sentinel };
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 505), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 505), RNG_OK);

    /* Draw once so both RNGs hold a cached spare */
    double z1_r = 0.0, z1_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z1_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z1_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z1_r == z1_t);

    /* len == 0 with std > 0 and std == 0: no-op, buffer and state unchanged */
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 0, 1.0, 2.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 0, 1.0, 0.0), RNG_OK);
    for (size_t i = 0; i < 5; i++) {
        EXPECT_TRUE(buf[i] == sentinel);
    }

    /* std == 0.0 with len > 0: fills with mean without advancing state or spare */
    EXPECT_RNG_STATUS(rng_fill_normal(buf, r, 3, -4.25, 0.0), RNG_OK);
    for (size_t i = 0; i < 3; i++) {
        EXPECT_TRUE(buf[i] == -4.25);
    }
    EXPECT_TRUE(buf[3] == sentinel && buf[4] == sentinel);

    /* Verify cached spare and u64 state still match twin */
    double z2_r = 0.0, z2_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z2_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z2_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z2_r == z2_t);

    uint64_t u_r = 0, u_t = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_t, twin), RNG_OK);
    EXPECT_TRUE(u_r == u_t);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_fill_normal_matches_scalar_odd_and_even(void) {
    bool passed = true;
    /* Mix odd (1, 7) and even (8) lengths to exercise Marsaglia spare across calls */
    const size_t lengths[3] = { 1, 7, 8 };
    const double mean = 2.5, std = 1.75;
    double buf[10];
    Rng *r_fill = nullptr, *r_scalar = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r_fill, 606), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_scalar, 606), RNG_OK);

    for (size_t k = 0; k < 3; k++) {
        const size_t len = lengths[k];
        for (size_t i = 0; i < 10; i++) {
            buf[i] = 999.0;
        }

        EXPECT_RNG_STATUS(rng_fill_normal(buf, r_fill, len, mean, std), RNG_OK);
        for (size_t i = 0; i < len; i++) {
            double expected = 0.0;
            EXPECT_RNG_STATUS(rng_normal(&expected, r_scalar, mean, std), RNG_OK);
            EXPECT_TRUE(isfinite(buf[i]));
            EXPECT_TRUE(buf[i] == expected);
        }
        /* Elements past len must remain untouched */
        for (size_t i = len; i < 10; i++) {
            EXPECT_TRUE(buf[i] == 999.0);
        }
    }

    /* Follow-up normal and u64 confirm spare cache and engine state stay identical */
    double z_fill = 0.0, z_scalar = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z_fill, r_fill, -1.0, 0.5), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z_scalar, r_scalar, -1.0, 0.5), RNG_OK);
    EXPECT_TRUE(z_fill == z_scalar);

    uint64_t u_fill = 0, u_scalar = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_fill, r_fill), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_scalar, r_scalar), RNG_OK);
    EXPECT_TRUE(u_fill == u_scalar);

cleanup:
    rng_free(&r_fill);
    rng_free(&r_scalar);
    return passed;
}

void run_rng_fill_tests(void) {
    RUN_TEST(test_rng_fill_uniform_errors);
    RUN_TEST(test_rng_fill_uniform_zero_len_noop);
    RUN_TEST(test_rng_fill_uniform_matches_scalar);
    RUN_TEST(test_rng_fill_normal_errors);
    RUN_TEST(test_rng_fill_normal_zero_len_and_zero_std);
    RUN_TEST(test_rng_fill_normal_matches_scalar_odd_and_even);
}
