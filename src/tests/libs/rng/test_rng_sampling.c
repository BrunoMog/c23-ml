#include <float.h>
#include <math.h>
#include <stdint.h>
#include "rng_test_utils.h"

/* ---------- 1. rng_u64 ---------- */

static bool test_rng_u64_null_args(void) {
    bool passed = true;
    const uint64_t sentinel = UINT64_C(0xdeadbeefcafebabe);
    uint64_t out = sentinel;
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 42), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 42), RNG_OK);

    EXPECT_RNG_STATUS(rng_u64(&out, nullptr), RNG_ERR_NULL_ARG);
    EXPECT_TRUE(out == sentinel);

    EXPECT_RNG_STATUS(rng_u64(nullptr, r), RNG_ERR_NULL_ARG);

    /* Ensure error did not advance r's state */
    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_u64_determinism_and_independence(void) {
    bool passed = true;
    Rng *r1 = nullptr, *r2 = nullptr, *r_diff = nullptr;

    /* Same seed (0) produces identical streams */
    EXPECT_RNG_STATUS(rng_create(&r1, 0), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r2, 0), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_diff, 1), RNG_OK);

    /* Advance r1 ahead first to check independence from r2 */
    uint64_t first_batch[64];
    for (size_t i = 0; i < 64; i++) {
        EXPECT_RNG_STATUS(rng_u64(&first_batch[i], r1), RNG_OK);
    }

    bool any_diff = false;
    for (size_t i = 0; i < 64; i++) {
        uint64_t v2 = 0, vd = 0;
        EXPECT_RNG_STATUS(rng_u64(&v2, r2), RNG_OK);
        EXPECT_RNG_STATUS(rng_u64(&vd, r_diff), RNG_OK);
        EXPECT_TRUE(first_batch[i] == v2);
        if (first_batch[i] != vd) {
            any_diff = true;
        }
    }
    EXPECT_TRUE(any_diff);

cleanup:
    rng_free(&r1);
    rng_free(&r2);
    rng_free(&r_diff);
    return passed;
}

static bool test_rng_u64_known_answer(void) {
    bool passed = true;
    /* Reference outputs of SplitMix64(seed = 0) -> Xoshiro256** */
    const uint64_t expected[4] = {
        UINT64_C(0x99ec5f36cb75f2b4),
        UINT64_C(0xbf6e1f784956452a),
        UINT64_C(0x1a5f849d4933e6e0),
        UINT64_C(0x6aa594f1262d2d2c),
    };
    Rng *r = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 0), RNG_OK);
    for (size_t i = 0; i < 4; i++) {
        uint64_t got = 0;
        EXPECT_RNG_STATUS(rng_u64(&got, r), RNG_OK);
        EXPECT_TRUE(got == expected[i]);
    }

cleanup:
    rng_free(&r);
    return passed;
}

/* ---------- 2. rng_uniform01 ---------- */

static bool test_rng_uniform01_null_args(void) {
    bool passed = true;
    const double sentinel = -123.5;
    double out = sentinel;
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 77), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 77), RNG_OK);

    EXPECT_RNG_STATUS(rng_uniform01(&out, nullptr), RNG_ERR_NULL_ARG);
    EXPECT_TRUE(out == sentinel);

    EXPECT_RNG_STATUS(rng_uniform01(nullptr, r), RNG_ERR_NULL_ARG);

    /* Ensure error did not advance r's state */
    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_uniform01_consistency_with_u64(void) {
    bool passed = true;
    Rng *r_u64 = nullptr, *r_dbl = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r_u64, 2026), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_dbl, 2026), RNG_OK);

    for (size_t i = 0; i < 256; i++) {
        uint64_t u = 0;
        double d = -1.0;
        EXPECT_RNG_STATUS(rng_u64(&u, r_u64), RNG_OK);
        EXPECT_RNG_STATUS(rng_uniform01(&d, r_dbl), RNG_OK);

        double expected = (double)(u >> 11) * 0x1.0p-53;
        EXPECT_TRUE(d == expected);
    }

cleanup:
    rng_free(&r_u64);
    rng_free(&r_dbl);
    return passed;
}

static bool test_rng_uniform01_range_and_stats(void) {
    bool passed = true;
    const size_t n = 20000;
    size_t bins[10] = { 0 };
    double sum = 0.0, sum_sq = 0.0;
    Rng *r = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 12345), RNG_OK);

    for (size_t i = 0; i < n; i++) {
        double x = -1.0;
        EXPECT_RNG_STATUS(rng_uniform01(&x, r), RNG_OK);
        EXPECT_TRUE(isfinite(x));
        EXPECT_TRUE(x >= 0.0 && x < 1.0);

        sum += x;
        sum_sq += x * x;
        size_t b = (size_t)(x * 10.0);
        if (b >= 10) {
            b = 9;
        }
        bins[b]++;
    }

    double mean = sum / (double)n;
    double var = (sum_sq / (double)n) - (mean * mean);
    EXPECT_NEAR(mean, 0.5, 0.02);
    EXPECT_NEAR(var, 1.0 / 12.0, 0.01);

    /* Expected 2000 per bucket; check generous bounds [1700, 2300] */
    for (size_t b = 0; b < 10; b++) {
        EXPECT_TRUE(bins[b] >= 1700 && bins[b] <= 2300);
    }

cleanup:
    rng_free(&r);
    return passed;
}

/* ---------- 3. rng_uniform_range ---------- */

static bool test_rng_uniform_range_errors(void) {
    bool passed = true;
    const double sentinel = 314.15;
    double out = sentinel;
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 555), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 555), RNG_OK);

    /* Null arguments */
    EXPECT_RNG_STATUS(rng_uniform_range(&out, nullptr, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(nullptr, r, 0.0, 1.0), RNG_ERR_NULL_ARG);

    /* NaN / Inf bounds */
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 0.0, nan("")), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, -INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 0.0, INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 0.0, -INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);

    /* Invalid range: high <= low */
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 0.0, 0.0), RNG_ERR_INVALID_RANGE);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 5.0, 5.0), RNG_ERR_INVALID_RANGE);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, 5.0, 2.0), RNG_ERR_INVALID_RANGE);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, -1.0, -5.0), RNG_ERR_INVALID_RANGE);
    EXPECT_TRUE(out == sentinel);

    /* Invalid range: finite bounds whose span (high - low) overflows double */
    EXPECT_RNG_STATUS(rng_uniform_range(&out, r, -DBL_MAX, DBL_MAX), RNG_ERR_INVALID_RANGE);
    EXPECT_TRUE(out == sentinel);

    /* Ensure none of the errors advanced r's state */
    uint64_t v_r = 0, v_twin = 0;
    EXPECT_RNG_STATUS(rng_u64(&v_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&v_twin, twin), RNG_OK);
    EXPECT_TRUE(v_r == v_twin);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_uniform_range_valid_and_stats(void) {
    bool passed = true;
    const double ranges[3][2] = {
        {  2.0,  5.0 },
        { -10.0, -3.0 },
        { -2.5,  7.5 },
    };
    Rng *r_range = nullptr, *r_u01 = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r_range, 888), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_u01, 888), RNG_OK);

    for (size_t k = 0; k < 3; k++) {
        const double low = ranges[k][0];
        const double high = ranges[k][1];
        const size_t n = 10000;
        double sum = 0.0, sum_sq = 0.0;

        for (size_t i = 0; i < n; i++) {
            double x = 0.0, u = 0.0;
            EXPECT_RNG_STATUS(rng_uniform_range(&x, r_range, low, high), RNG_OK);
            EXPECT_RNG_STATUS(rng_uniform01(&u, r_u01), RNG_OK);

            EXPECT_TRUE(isfinite(x));
            EXPECT_TRUE(x >= low && x < high);
            EXPECT_TRUE(x == low + ((high - low) * u));

            sum += x;
            sum_sq += x * x;
        }

        double expected_mean = 0.5 * (low + high);
        double span = high - low;
        double expected_var = (span * span) / 12.0;
        double mean = sum / (double)n;
        double var = (sum_sq / (double)n) - (mean * mean);

        EXPECT_NEAR(mean, expected_mean, 0.05 * span);
        EXPECT_NEAR(var, expected_var, 0.05 * expected_var);
    }

cleanup:
    rng_free(&r_range);
    rng_free(&r_u01);
    return passed;
}

/* ---------- 4. rng_normal ---------- */

static bool test_rng_normal_errors_and_state_preservation(void) {
    bool passed = true;
    const double sentinel = 999.25;
    double out = sentinel;
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 321), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 321), RNG_OK);

    /* Draw once so both RNGs hold a cached Marsaglia polar spare */
    double z1_r = 0.0, z1_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z1_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z1_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z1_r == z1_t);

    /* Null arguments */
    EXPECT_RNG_STATUS(rng_normal(&out, nullptr, 0.0, 1.0), RNG_ERR_NULL_ARG);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(nullptr, r, 0.0, 1.0), RNG_ERR_NULL_ARG);

    /* NaN / Inf parameters */
    EXPECT_RNG_STATUS(rng_normal(&out, r, nan(""), 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, -INFINITY, 1.0), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, 0.0, nan("")), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, 0.0, INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, 0.0, -INFINITY), RNG_ERR_NAN_OR_INF);
    EXPECT_TRUE(out == sentinel);

    /* Negative std */
    EXPECT_RNG_STATUS(rng_normal(&out, r, 0.0, -1.0), RNG_ERR_INVALID_STD);
    EXPECT_TRUE(out == sentinel);
    EXPECT_RNG_STATUS(rng_normal(&out, r, 5.0, -1e-12), RNG_ERR_INVALID_STD);
    EXPECT_TRUE(out == sentinel);

    /* Ensure neither the cached spare nor the underlying u64 state changed */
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

static bool test_rng_normal_zero_std_preserves_state(void) {
    bool passed = true;
    Rng *r = nullptr, *twin = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 654), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&twin, 654), RNG_OK);

    /* std == 0.0 before any draw must not advance state */
    const double means[3] = { 0.0, 3.75, -12.5 };
    for (size_t i = 0; i < 3; i++) {
        double out = 99.0;
        EXPECT_RNG_STATUS(rng_normal(&out, r, means[i], 0.0), RNG_OK);
        EXPECT_TRUE(out == means[i]);
    }

    uint64_t u_r = 0, u_t = 0;
    EXPECT_RNG_STATUS(rng_u64(&u_r, r), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u_t, twin), RNG_OK);
    EXPECT_TRUE(u_r == u_t);

    /* std == 0.0 when has_spare == true must not consume cached spare */
    double z1_r = 0.0, z1_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z1_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z1_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z1_r == z1_t);

    double out = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&out, r, -7.25, 0.0), RNG_OK);
    EXPECT_TRUE(out == -7.25);

    double z2_r = 0.0, z2_t = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z2_r, r, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z2_t, twin, 0.0, 1.0), RNG_OK);
    EXPECT_TRUE(z2_r == z2_t);

cleanup:
    rng_free(&r);
    rng_free(&twin);
    return passed;
}

static bool test_rng_normal_spare_caching_and_rescaling(void) {
    bool passed = true;
    Rng *r_std = nullptr, *r_scaled = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r_std, 9876), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r_scaled, 9876), RNG_OK);

    /* r_std draws two N(0, 1) variates (2nd comes from Marsaglia spare cache) */
    double z1 = 0.0, z2 = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&z1, r_std, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&z2, r_std, 0.0, 1.0), RNG_OK);

    /* r_scaled draws 1st with N(0, 1), then 2nd with N(10.0, 2.5) */
    double y1 = 0.0, y2 = 0.0;
    EXPECT_RNG_STATUS(rng_normal(&y1, r_scaled, 0.0, 1.0), RNG_OK);
    EXPECT_RNG_STATUS(rng_normal(&y2, r_scaled, 10.0, 2.5), RNG_OK);

    EXPECT_TRUE(y1 == z1);
    EXPECT_NEAR(y2, 10.0 + (2.5 * z2), 1e-12);

    /* Underlying u64 states must remain synchronized */
    uint64_t u1 = 0, u2 = 0;
    EXPECT_RNG_STATUS(rng_u64(&u1, r_std), RNG_OK);
    EXPECT_RNG_STATUS(rng_u64(&u2, r_scaled), RNG_OK);
    EXPECT_TRUE(u1 == u2);

cleanup:
    rng_free(&r_std);
    rng_free(&r_scaled);
    return passed;
}

static bool test_rng_normal_stats_and_reproducibility(void) {
    bool passed = true;
    const double params[2][2] = {
        { 0.0, 1.0 },
        { 5.0, 2.5 },
    };
    const size_t n = 50000;
    Rng *r1 = nullptr, *r2 = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r1, 424242), RNG_OK);
    EXPECT_RNG_STATUS(rng_create(&r2, 424242), RNG_OK);

    for (size_t k = 0; k < 2; k++) {
        const double target_mean = params[k][0];
        const double target_std = params[k][1];
        double sum = 0.0, sum_sq = 0.0;
        size_t low_tail = 0, high_tail = 0;

        for (size_t i = 0; i < n; i++) {
            double x1 = 0.0, x2 = 0.0;
            EXPECT_RNG_STATUS(rng_normal(&x1, r1, target_mean, target_std), RNG_OK);
            EXPECT_RNG_STATUS(rng_normal(&x2, r2, target_mean, target_std), RNG_OK);

            EXPECT_TRUE(isfinite(x1));
            EXPECT_TRUE(x1 == x2);

            sum += x1;
            sum_sq += x1 * x1;
            if (x1 < target_mean - (2.0 * target_std)) {
                low_tail++;
            } else if (x1 > target_mean + (2.0 * target_std)) {
                high_tail++;
            }
        }

        double mean = sum / (double)n;
        double var = (sum_sq / (double)n) - (mean * mean);
        double std_est = sqrt(var);

        EXPECT_NEAR(mean, target_mean, 0.05 * target_std);
        EXPECT_NEAR(std_est, target_std, 0.05 * target_std);

        /* ~2.275% (~1138) expected in each 2-sigma tail */
        EXPECT_TRUE(low_tail > 800 && high_tail > 800);
    }

cleanup:
    rng_free(&r1);
    rng_free(&r2);
    return passed;
}

void run_rng_sampling_tests(void) {
    RUN_TEST(test_rng_u64_null_args);
    RUN_TEST(test_rng_u64_determinism_and_independence);
    RUN_TEST(test_rng_u64_known_answer);
    RUN_TEST(test_rng_uniform01_null_args);
    RUN_TEST(test_rng_uniform01_consistency_with_u64);
    RUN_TEST(test_rng_uniform01_range_and_stats);
    RUN_TEST(test_rng_uniform_range_errors);
    RUN_TEST(test_rng_uniform_range_valid_and_stats);
    RUN_TEST(test_rng_normal_errors_and_state_preservation);
    RUN_TEST(test_rng_normal_zero_std_preserves_state);
    RUN_TEST(test_rng_normal_spare_caching_and_rescaling);
    RUN_TEST(test_rng_normal_stats_and_reproducibility);
}
