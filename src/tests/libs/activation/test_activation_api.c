#include <limits.h>
#include <string.h>
#include "activation_test_utils.h"

/* ---------- 1. Metadata & status strings ---------- */

static bool test_act_status_str(void) {
    bool passed = true;
    const ActStatus all_statuses[] = {
        ACT_OK,
        ACT_ERR_NULL_ARG,
        ACT_ERR_SHAPE_MISMATCH,
        ACT_ERR_INVALID_TYPE,
    };
    const size_t count = sizeof(all_statuses) / sizeof(all_statuses[0]);

    const char *unknown_neg = act_status_str((ActStatus)-1);
    const char *unknown_pos = act_status_str((ActStatus)999);
    EXPECT_TRUE(unknown_neg != nullptr);
    EXPECT_TRUE(unknown_neg[0] != '\0');
    EXPECT_TRUE(strcmp(unknown_neg, unknown_pos) == 0);

    for (size_t i = 0; i < count; i++) {
        const char *msg = act_status_str(all_statuses[i]);
        EXPECT_TRUE(msg != nullptr);
        EXPECT_TRUE(msg[0] != '\0');
        EXPECT_TRUE(strcmp(msg, unknown_neg) != 0);

        for (size_t j = i + 1; j < count; j++) {
            const char *other = act_status_str(all_statuses[j]);
            EXPECT_TRUE(strcmp(msg, other) != 0);
        }
    }

cleanup:
    return passed;
}

static bool test_act_name(void) {
    bool passed = true;

    EXPECT_TRUE(strcmp(act_name(ACT_IDENTITY), "identity") == 0);
    EXPECT_TRUE(strcmp(act_name(ACT_RELU), "relu") == 0);
    EXPECT_TRUE(strcmp(act_name(ACT_SIGMOID), "sigmoid") == 0);
    EXPECT_TRUE(strcmp(act_name(ACT_TANH), "tanh") == 0);

    EXPECT_TRUE(strcmp(act_name((ActivationType)-1), "unknown") == 0);
    EXPECT_TRUE(strcmp(act_name((ActivationType)4), "unknown") == 0);
    EXPECT_TRUE(strcmp(act_name((ActivationType)999), "unknown") == 0);

cleanup:
    return passed;
}

static bool test_act_is_valid(void) {
    bool passed = true;

    EXPECT_TRUE(act_is_valid(ACT_IDENTITY));
    EXPECT_TRUE(act_is_valid(ACT_RELU));
    EXPECT_TRUE(act_is_valid(ACT_SIGMOID));
    EXPECT_TRUE(act_is_valid(ACT_TANH));

    EXPECT_TRUE(!act_is_valid((ActivationType)-1));
    EXPECT_TRUE(!act_is_valid((ActivationType)INT_MIN));
    EXPECT_TRUE(!act_is_valid((ActivationType)4));
    EXPECT_TRUE(!act_is_valid((ActivationType)999));

cleanup:
    return passed;
}

/* ---------- 2. Error validation (act_forward & act_derivative) ---------- */

static bool test_act_forward_errors(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = 42.5;
    Matrix *in = nullptr, *out = nullptr, *out_bad_rows = nullptr, *out_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 3, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, rows, 4), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(1.5, in), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);

    /* Null arguments (takes precedence over invalid type) */
    EXPECT_ACT_STATUS(act_forward(nullptr, in, ACT_RELU), ACT_ERR_NULL_ARG);
    EXPECT_ACT_STATUS(act_forward(out, nullptr, ACT_RELU), ACT_ERR_NULL_ARG);
    EXPECT_ACT_STATUS(act_forward(nullptr, nullptr, (ActivationType)-1), ACT_ERR_NULL_ARG);

    /* Invalid activation type (takes precedence over shape mismatch) */
    EXPECT_ACT_STATUS(act_forward(out, in, (ActivationType)-1), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_forward(out, in, (ActivationType)4), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_forward(out, in, (ActivationType)999), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_forward(out_bad_rows, in, (ActivationType)999), ACT_ERR_INVALID_TYPE);

    /* Shape mismatch (rows and cols) */
    EXPECT_ACT_STATUS(act_forward(out_bad_rows, in, ACT_SIGMOID), ACT_ERR_SHAPE_MISMATCH);
    EXPECT_ACT_STATUS(act_forward(out_bad_cols, in, ACT_TANH), ACT_ERR_SHAPE_MISMATCH);

    /* All output buffers must remain untouched */
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_cols, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    return passed;
}

static bool test_act_derivative_errors(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double sentinel = -17.25;
    Matrix *z = nullptr, *out = nullptr, *out_bad_rows = nullptr, *out_bad_cols = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_rows, 3, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out_bad_cols, rows, 4), MAT_OK);

    EXPECT_MAT_STATUS(mat_fill(1.5, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_rows), MAT_OK);
    EXPECT_MAT_STATUS(mat_fill(sentinel, out_bad_cols), MAT_OK);

    /* Null arguments (takes precedence over invalid type) */
    EXPECT_ACT_STATUS(act_derivative(nullptr, z, ACT_RELU), ACT_ERR_NULL_ARG);
    EXPECT_ACT_STATUS(act_derivative(out, nullptr, ACT_RELU), ACT_ERR_NULL_ARG);
    EXPECT_ACT_STATUS(act_derivative(nullptr, nullptr, (ActivationType)-1), ACT_ERR_NULL_ARG);

    /* Invalid activation type (takes precedence over shape mismatch) */
    EXPECT_ACT_STATUS(act_derivative(out, z, (ActivationType)-1), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_derivative(out, z, (ActivationType)4), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_derivative(out, z, (ActivationType)999), ACT_ERR_INVALID_TYPE);
    EXPECT_ACT_STATUS(act_derivative(out_bad_rows, z, (ActivationType)999), ACT_ERR_INVALID_TYPE);

    /* Shape mismatch (rows and cols) */
    EXPECT_ACT_STATUS(act_derivative(out_bad_rows, z, ACT_SIGMOID), ACT_ERR_SHAPE_MISMATCH);
    EXPECT_ACT_STATUS(act_derivative(out_bad_cols, z, ACT_TANH), ACT_ERR_SHAPE_MISMATCH);

    /* All output buffers must remain untouched */
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < cols; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_rows, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < 4; c++) {
            double val = 0.0;
            EXPECT_MAT_STATUS(mat_get(&val, out_bad_cols, r, c), MAT_OK);
            EXPECT_TRUE(val == sentinel);
        }
    }

cleanup:
    mat_free(&z);
    mat_free(&out);
    mat_free(&out_bad_rows);
    mat_free(&out_bad_cols);
    return passed;
}

/* ---------- 3. Out-of-place, in-place & degenerate shapes ---------- */

static bool test_act_out_of_place_and_in_place(void) {
    bool passed = true;
    const size_t rows = 2, cols = 3;
    const double vals[6] = { -2.5, -0.5, 0.0, 0.25, 1.0, 3.5 };
    const ActivationType types[4] = { ACT_IDENTITY, ACT_RELU, ACT_SIGMOID, ACT_TANH };
    Matrix *in = nullptr, *out = nullptr, *inplace = nullptr;

    EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&out, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&inplace, rows, cols), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(in, vals, rows * cols), MAT_OK);

    for (size_t t = 0; t < 4; t++) {
        /* Forward: out-of-place vs in-place */
        EXPECT_MAT_STATUS(mat_fill(-999.0, out), MAT_OK);
        EXPECT_MAT_STATUS(mat_copy(inplace, in), MAT_OK);
        EXPECT_ACT_STATUS(act_forward(out, in, types[t]), ACT_OK);
        EXPECT_ACT_STATUS(act_forward(inplace, inplace, types[t]), ACT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vo = 0.0, vi = 0.0, vin = 0.0;
                EXPECT_MAT_STATUS(mat_get(&vo, out, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&vi, inplace, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&vin, in, r, c), MAT_OK);
                EXPECT_TRUE(vo == vi);
                EXPECT_TRUE(vin == vals[r * cols + c]);
            }
        }

        /* Derivative: out-of-place vs in-place */
        EXPECT_MAT_STATUS(mat_fill(999.0, out), MAT_OK);
        EXPECT_MAT_STATUS(mat_copy(inplace, in), MAT_OK);
        EXPECT_ACT_STATUS(act_derivative(out, in, types[t]), ACT_OK);
        EXPECT_ACT_STATUS(act_derivative(inplace, inplace, types[t]), ACT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double vo = 0.0, vi = 0.0, vin = 0.0;
                EXPECT_MAT_STATUS(mat_get(&vo, out, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&vi, inplace, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&vin, in, r, c), MAT_OK);
                EXPECT_TRUE(vo == vi);
                EXPECT_TRUE(vin == vals[r * cols + c]);
            }
        }
    }

cleanup:
    mat_free(&in);
    mat_free(&out);
    mat_free(&inplace);
    return passed;
}

static bool test_act_degenerate_shapes(void) {
    bool passed = true;
    const size_t shapes[3][2] = { { 1, 1 }, { 1, 4 }, { 4, 1 } };
    Matrix *in = nullptr, *out_fwd = nullptr, *out_drv = nullptr;

    for (size_t s = 0; s < 3; s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];

        EXPECT_MAT_STATUS(mat_create(&in, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&out_fwd, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_create(&out_drv, rows, cols), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out_fwd), MAT_OK);
        EXPECT_MAT_STATUS(mat_fill(999.0, out_drv), MAT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double z = ((double)(r * cols + c) - 1.5) * 0.75;
                EXPECT_MAT_STATUS(mat_set(z, in, r, c), MAT_OK);
            }
        }

        EXPECT_ACT_STATUS(act_forward(out_fwd, in, ACT_TANH), ACT_OK);
        EXPECT_ACT_STATUS(act_derivative(out_drv, in, ACT_TANH), ACT_OK);

        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                double z = ((double)(r * cols + c) - 1.5) * 0.75;
                double t = tanh(z);
                double gf = 0.0, gd = 0.0;
                EXPECT_MAT_STATUS(mat_get(&gf, out_fwd, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gd, out_drv, r, c), MAT_OK);
                EXPECT_NEAR(gf, t, fp_tol(fabs(t)));
                EXPECT_NEAR(gd, 1.0 - (t * t), fp_tol(1.0));
            }
        }

        mat_free(&in);
        mat_free(&out_fwd);
        mat_free(&out_drv);
    }

cleanup:
    mat_free(&in);
    mat_free(&out_fwd);
    mat_free(&out_drv);
    return passed;
}

void run_activation_api_tests(void) {
    RUN_TEST(test_act_status_str);
    RUN_TEST(test_act_name);
    RUN_TEST(test_act_is_valid);
    RUN_TEST(test_act_forward_errors);
    RUN_TEST(test_act_derivative_errors);
    RUN_TEST(test_act_out_of_place_and_in_place);
    RUN_TEST(test_act_degenerate_shapes);
}
