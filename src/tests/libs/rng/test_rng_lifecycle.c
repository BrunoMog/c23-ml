#include <stdint.h>
#include <string.h>
#include "rng_test_utils.h"
#include "../../test_oom_wrap.h"

static bool test_rng_create_null_arg(void) {
    bool passed = true;

    EXPECT_RNG_STATUS(rng_create(nullptr, 42), RNG_ERR_NULL_ARG);

cleanup:
    return passed;
}

static bool test_rng_create_not_null_handle(void) {
    bool passed = true;
    Rng *r = nullptr;

    EXPECT_RNG_STATUS(rng_create(&r, 42), RNG_OK);
    EXPECT_TRUE(r != nullptr);
    Rng *orig = r;

    EXPECT_RNG_STATUS(rng_create(&r, 99), RNG_ERR_NOT_NULL_RNG);
    EXPECT_TRUE(r == orig);

cleanup:
    rng_free(&r);
    return passed;
}

static bool test_rng_create_oom(void) {
    bool passed = true;
    Rng *r = nullptr;

    test_oom_fail_next_calloc(true);
    EXPECT_RNG_STATUS(rng_create(&r, 42), RNG_ERR_OOM);
    EXPECT_TRUE(r == nullptr);

cleanup:
    test_oom_fail_next_calloc(false);
    rng_free(&r);
    return passed;
}

static bool test_rng_create_valid_seeds(void) {
    bool passed = true;
    const uint64_t seeds[3] = { 0, 42, UINT64_MAX };
    Rng *r = nullptr;

    for (size_t i = 0; i < 3; i++) {
        uint64_t v1 = 0, v2 = 0;
        EXPECT_RNG_STATUS(rng_create(&r, seeds[i]), RNG_OK);
        EXPECT_TRUE(r != nullptr);

        /* Ensure the seeded state is non-degenerate (especially for seed == 0) */
        EXPECT_RNG_STATUS(rng_u64(&v1, r), RNG_OK);
        EXPECT_RNG_STATUS(rng_u64(&v2, r), RNG_OK);
        EXPECT_TRUE(v1 != 0 || v2 != 0);
        EXPECT_TRUE(v1 != v2);

        rng_free(&r);
        EXPECT_TRUE(r == nullptr);
    }

cleanup:
    rng_free(&r);
    return passed;
}

static bool test_rng_free_null_and_double_free(void) {
    bool passed = true;
    Rng *r = nullptr;

    rng_free(nullptr);
    rng_free(&r);
    EXPECT_TRUE(r == nullptr);

    EXPECT_RNG_STATUS(rng_create(&r, 123), RNG_OK);
    EXPECT_TRUE(r != nullptr);
    rng_free(&r);
    EXPECT_TRUE(r == nullptr);
    rng_free(&r);
    EXPECT_TRUE(r == nullptr);

cleanup:
    rng_free(&r);
    return passed;
}

static bool test_rng_status_str(void) {
    bool passed = true;
    const RngStatus all_statuses[] = {
        RNG_OK,
        RNG_ERR_NULL_ARG,
        RNG_ERR_NOT_NULL_RNG,
        RNG_ERR_OOM,
        RNG_ERR_NAN_OR_INF,
        RNG_ERR_INVALID_RANGE,
        RNG_ERR_INVALID_STD,
    };
    const size_t count = sizeof(all_statuses) / sizeof(all_statuses[0]);

    const char *unknown_neg = rng_status_str((RngStatus)-1);
    const char *unknown_pos = rng_status_str((RngStatus)999);
    EXPECT_TRUE(unknown_neg != nullptr);
    EXPECT_TRUE(unknown_neg[0] != '\0');
    EXPECT_TRUE(strcmp(unknown_neg, unknown_pos) == 0);

    for (size_t i = 0; i < count; i++) {
        const char *msg = rng_status_str(all_statuses[i]);
        EXPECT_TRUE(msg != nullptr);
        EXPECT_TRUE(msg[0] != '\0');
        EXPECT_TRUE(strcmp(msg, unknown_neg) != 0);

        for (size_t j = i + 1; j < count; j++) {
            const char *other = rng_status_str(all_statuses[j]);
            EXPECT_TRUE(strcmp(msg, other) != 0);
        }
    }

cleanup:
    return passed;
}

void run_rng_lifecycle_tests(void) {
    RUN_TEST(test_rng_create_null_arg);
    RUN_TEST(test_rng_create_not_null_handle);
    RUN_TEST(test_rng_create_oom);
    RUN_TEST(test_rng_create_valid_seeds);
    RUN_TEST(test_rng_free_null_and_double_free);
    RUN_TEST(test_rng_status_str);
}
