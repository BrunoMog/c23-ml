#include <float.h>
#include "activation_test_utils.h"

/* ---------- 1. Per-activation values & mathematical properties ---------- */

static bool test_activation_identity(void) {
    bool passed = true;
    const double vals[6] = { -100.5, -1.0, 0.0, 0.25, 1.0, 42.75 };
    Matrix *z = nullptr, *fwd = nullptr, *drv = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&fwd, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&drv, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(z, vals, 6), MAT_OK);

    EXPECT_ACT_STATUS(act_forward(fwd, z, ACT_IDENTITY), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, z, ACT_IDENTITY), ACT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double gf = 0.0, gd = 0.0;
            EXPECT_MAT_STATUS(mat_get(&gf, fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gd, drv, r, c), MAT_OK);
            EXPECT_TRUE(gf == vals[r * 3 + c]);
            EXPECT_TRUE(gd == 1.0);
        }
    }

cleanup:
    mat_free(&z);
    mat_free(&fwd);
    mat_free(&drv);
    return passed;
}

static bool test_activation_relu(void) {
    bool passed = true;
    const double vals[6] = { -10.5, -1e-9, 0.0, 1e-9, 2.5, 100.0 };
    const double exp_fwd[6] = { 0.0, 0.0, 0.0, 1e-9, 2.5, 100.0 };
    const double exp_drv[6] = { 0.0, 0.0, 0.0, 1.0, 1.0, 1.0 };
    Matrix *z = nullptr, *fwd = nullptr, *drv = nullptr;
    Matrix *sz = nullptr, *lhs = nullptr, *rhs = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&fwd, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&drv, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sz, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&lhs, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&rhs, 2, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(z, vals, 6), MAT_OK);

    EXPECT_ACT_STATUS(act_forward(fwd, z, ACT_RELU), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, z, ACT_RELU), ACT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double gf = 0.0, gd = 0.0;
            EXPECT_MAT_STATUS(mat_get(&gf, fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gd, drv, r, c), MAT_OK);
            EXPECT_TRUE(gf == exp_fwd[r * 3 + c]);
            EXPECT_TRUE(gd == exp_drv[r * 3 + c]);
        }
    }

    /* Positive homogeneity: relu(s * z) == s * relu(z) for s > 0 */
    const double s = 3.5;
    EXPECT_MAT_STATUS(mat_copy(sz, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(sz, s), MAT_OK);
    EXPECT_ACT_STATUS(act_forward(lhs, sz, ACT_RELU), ACT_OK);

    EXPECT_MAT_STATUS(mat_copy(rhs, fwd), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(rhs, s), MAT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 3; c++) {
            double vl = 0.0, vr = 0.0;
            EXPECT_MAT_STATUS(mat_get(&vl, lhs, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&vr, rhs, r, c), MAT_OK);
            EXPECT_NEAR(vl, vr, fp_tol(fmax(fabs(vl), fabs(vr))));
        }
    }

cleanup:
    mat_free(&z);
    mat_free(&fwd);
    mat_free(&drv);
    mat_free(&sz);
    mat_free(&lhs);
    mat_free(&rhs);
    return passed;
}

static bool test_activation_sigmoid(void) {
    bool passed = true;
    const double vals[8] = { -1000.0, -5.0, -1.0, 0.0, 1.0, 5.0, 1000.0, 0.5 };
    Matrix *z = nullptr, *neg_z = nullptr;
    Matrix *fwd = nullptr, *neg_fwd = nullptr, *drv = nullptr, *neg_drv = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&fwd, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_fwd, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&drv, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_drv, 2, 4), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(z, vals, 8), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(neg_z, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(neg_z, -1.0), MAT_OK);

    EXPECT_ACT_STATUS(act_forward(fwd, z, ACT_SIGMOID), ACT_OK);
    EXPECT_ACT_STATUS(act_forward(neg_fwd, neg_z, ACT_SIGMOID), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, z, ACT_SIGMOID), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(neg_drv, neg_z, ACT_SIGMOID), ACT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            double vz = vals[r * 4 + c];
            double gf = 0.0, gnf = 0.0, gd = 0.0, gnd = 0.0;
            EXPECT_MAT_STATUS(mat_get(&gf, fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gnf, neg_fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gd, drv, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gnd, neg_drv, r, c), MAT_OK);

            EXPECT_TRUE(isfinite(gf));
            EXPECT_TRUE(isfinite(gd));
            EXPECT_TRUE(gf >= 0.0 && gf <= 1.0);
            EXPECT_TRUE(gd >= 0.0 && gd <= 0.25 + 1e-15);

            /* Symmetry: sigmoid(-z) == 1 - sigmoid(z), sigmoid'(-z) == sigmoid'(z) */
            EXPECT_NEAR(gnf, 1.0 - gf, fp_tol(1.0));
            EXPECT_NEAR(gnd, gd, fp_tol(1.0));

            if (fabs(vz) <= 10.0) {
                double expected_s = 1.0 / (1.0 + exp(-vz));
                double expected_d = expected_s * (1.0 - expected_s);
                EXPECT_NEAR(gf, expected_s, fp_tol(1.0));
                EXPECT_NEAR(gd, expected_d, fp_tol(1.0));
            }
        }
    }

    /* Key exact & extreme saturation points */
    double s0 = 0.0, d0 = 0.0, s_neg = 1.0, s_pos = 0.0, d_neg = 1.0, d_pos = 1.0;
    EXPECT_MAT_STATUS(mat_get(&s0, fwd, 0, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d0, drv, 0, 3), MAT_OK);
    EXPECT_NEAR(s0, 0.5, fp_tol(1.0));
    EXPECT_NEAR(d0, 0.25, fp_tol(1.0));

    EXPECT_MAT_STATUS(mat_get(&s_neg, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d_neg, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&s_pos, fwd, 1, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d_pos, drv, 1, 2), MAT_OK);
    EXPECT_NEAR(s_neg, 0.0, fp_tol(1.0));
    EXPECT_NEAR(d_neg, 0.0, fp_tol(1.0));
    EXPECT_NEAR(s_pos, 1.0, fp_tol(1.0));
    EXPECT_NEAR(d_pos, 0.0, fp_tol(1.0));

cleanup:
    mat_free(&z);
    mat_free(&neg_z);
    mat_free(&fwd);
    mat_free(&neg_fwd);
    mat_free(&drv);
    mat_free(&neg_drv);
    return passed;
}

static bool test_activation_tanh(void) {
    bool passed = true;
    const double vals[8] = { -1000.0, -3.0, -0.75, 0.0, 0.75, 3.0, 1000.0, 0.4 };
    Matrix *z = nullptr, *neg_z = nullptr, *two_z = nullptr;
    Matrix *fwd = nullptr, *neg_fwd = nullptr, *drv = nullptr, *neg_drv = nullptr, *sig2z = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&two_z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&fwd, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_fwd, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&drv, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_drv, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&sig2z, 2, 4), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(z, vals, 8), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(neg_z, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(neg_z, -1.0), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(two_z, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_mul_scalar(two_z, 2.0), MAT_OK);

    EXPECT_ACT_STATUS(act_forward(fwd, z, ACT_TANH), ACT_OK);
    EXPECT_ACT_STATUS(act_forward(neg_fwd, neg_z, ACT_TANH), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, z, ACT_TANH), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(neg_drv, neg_z, ACT_TANH), ACT_OK);
    EXPECT_ACT_STATUS(act_forward(sig2z, two_z, ACT_SIGMOID), ACT_OK);

    for (size_t r = 0; r < 2; r++) {
        for (size_t c = 0; c < 4; c++) {
            double vz = vals[r * 4 + c];
            double gf = 0.0, gnf = 0.0, gd = 0.0, gnd = 0.0, gs2 = 0.0;
            EXPECT_MAT_STATUS(mat_get(&gf, fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gnf, neg_fwd, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gd, drv, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gnd, neg_drv, r, c), MAT_OK);
            EXPECT_MAT_STATUS(mat_get(&gs2, sig2z, r, c), MAT_OK);

            EXPECT_TRUE(isfinite(gf));
            EXPECT_TRUE(isfinite(gd));
            EXPECT_TRUE(gf >= -1.0 && gf <= 1.0);
            EXPECT_TRUE(gd >= 0.0 && gd <= 1.0 + 1e-15);

            /* Odd forward, even derivative, and tanh(z) == 2 * sigmoid(2 * z) - 1 */
            EXPECT_NEAR(gnf, -gf, fp_tol(1.0));
            EXPECT_NEAR(gnd, gd, fp_tol(1.0));
            EXPECT_NEAR(gf, (2.0 * gs2) - 1.0, fp_tol(1.0));

            double expected_t = tanh(vz);
            EXPECT_NEAR(gf, expected_t, fp_tol(1.0));
            EXPECT_NEAR(gd, 1.0 - (expected_t * expected_t), fp_tol(1.0));
        }
    }

    /* Key exact & extreme saturation points */
    double t0 = 1.0, d0 = 0.0, t_neg = 0.0, t_pos = 0.0, d_neg = 1.0, d_pos = 1.0;
    EXPECT_MAT_STATUS(mat_get(&t0, fwd, 0, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d0, drv, 0, 3), MAT_OK);
    EXPECT_NEAR(t0, 0.0, fp_tol(1.0));
    EXPECT_NEAR(d0, 1.0, fp_tol(1.0));

    EXPECT_MAT_STATUS(mat_get(&t_neg, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d_neg, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&t_pos, fwd, 1, 2), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&d_pos, drv, 1, 2), MAT_OK);
    EXPECT_NEAR(t_neg, -1.0, fp_tol(1.0));
    EXPECT_NEAR(d_neg, 0.0, fp_tol(1.0));
    EXPECT_NEAR(t_pos, 1.0, fp_tol(1.0));
    EXPECT_NEAR(d_pos, 0.0, fp_tol(1.0));

cleanup:
    mat_free(&z);
    mat_free(&neg_z);
    mat_free(&two_z);
    mat_free(&fwd);
    mat_free(&neg_fwd);
    mat_free(&drv);
    mat_free(&neg_drv);
    mat_free(&sig2z);
    return passed;
}

/* ---------- 2. Numerical gradient check (central finite differences) ---------- */

static bool test_activation_numerical_gradient_check(void) {
    bool passed = true;
    /* Smooth points away from z = 0 so ReLU is differentiable everywhere on the grid */
    const double vals[8] = { -3.0, -1.5, -0.5, -0.1, 0.1, 0.5, 1.5, 3.0 };
    const ActivationType types[4] = { ACT_IDENTITY, ACT_RELU, ACT_SIGMOID, ACT_TANH };
    const double h = 1e-6;
    Matrix *z = nullptr, *z_plus = nullptr, *z_minus = nullptr;
    Matrix *f_plus = nullptr, *f_minus = nullptr, *analytic = nullptr;

    EXPECT_MAT_STATUS(mat_create(&z, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_plus, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&z_minus, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&f_plus, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&f_minus, 2, 4), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&analytic, 2, 4), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(z, vals, 8), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(z_plus, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(z_plus, h), MAT_OK);
    EXPECT_MAT_STATUS(mat_copy(z_minus, z), MAT_OK);
    EXPECT_MAT_STATUS(mat_add_scalar(z_minus, -h), MAT_OK);

    for (size_t t = 0; t < 4; t++) {
        EXPECT_ACT_STATUS(act_forward(f_plus, z_plus, types[t]), ACT_OK);
        EXPECT_ACT_STATUS(act_forward(f_minus, z_minus, types[t]), ACT_OK);
        EXPECT_ACT_STATUS(act_derivative(analytic, z, types[t]), ACT_OK);

        for (size_t r = 0; r < 2; r++) {
            for (size_t c = 0; c < 4; c++) {
                double fp = 0.0, fm = 0.0, gd = 0.0;
                EXPECT_MAT_STATUS(mat_get(&fp, f_plus, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&fm, f_minus, r, c), MAT_OK);
                EXPECT_MAT_STATUS(mat_get(&gd, analytic, r, c), MAT_OK);

                double numeric = (fp - fm) / (2.0 * h);
                EXPECT_NEAR(gd, numeric, 1e-7);
            }
        }
    }

cleanup:
    mat_free(&z);
    mat_free(&z_plus);
    mat_free(&z_minus);
    mat_free(&f_plus);
    mat_free(&f_minus);
    mat_free(&analytic);
    return passed;
}

/* ---------- 3. Floating-point policy: NaN propagation & +/-Inf stability ---------- */

static bool test_activation_nonfinite_nan_and_inf(void) {
    bool passed = true;
    /* Construct { +Inf, -Inf, NaN } strictly via public matrix.h arithmetic */
    const double base_a[3] = { DBL_MAX, -DBL_MAX, DBL_MAX };
    const double base_c[3] = { 0.0, 0.0, -DBL_MAX };
    Matrix *a = nullptr, *c = nullptr, *inf_mat = nullptr, *neg_inf_c = nullptr;
    Matrix *special = nullptr, *fwd = nullptr, *drv = nullptr;

    EXPECT_MAT_STATUS(mat_create(&a, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&c, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&inf_mat, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&neg_inf_c, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&special, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&fwd, 1, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_create(&drv, 1, 3), MAT_OK);

    EXPECT_MAT_STATUS(mat_from_array(a, base_a, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_from_array(c, base_c, 3), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(inf_mat, a, a), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(neg_inf_c, c, c), MAT_OK);
    EXPECT_MAT_STATUS(mat_add(special, inf_mat, neg_inf_c), MAT_OK);

    double v0 = 0.0, v1 = 0.0, v2 = 0.0;
    EXPECT_MAT_STATUS(mat_get(&v0, special, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, special, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, special, 0, 2), MAT_OK);
    EXPECT_TRUE(isinf(v0) && v0 > 0.0);
    EXPECT_TRUE(isinf(v1) && v1 < 0.0);
    EXPECT_TRUE(isnan(v2));

    /* ACT_IDENTITY: fwd = {+Inf, -Inf, NaN}, drv = {1, 1, NaN} */
    EXPECT_ACT_STATUS(act_forward(fwd, special, ACT_IDENTITY), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, special, ACT_IDENTITY), ACT_OK);
    EXPECT_MAT_STATUS(mat_get(&v0, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, fwd, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, fwd, 0, 2), MAT_OK);
    EXPECT_TRUE(isinf(v0) && v0 > 0.0);
    EXPECT_TRUE(isinf(v1) && v1 < 0.0);
    EXPECT_TRUE(isnan(v2));
    EXPECT_MAT_STATUS(mat_get(&v0, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, drv, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, drv, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 1.0);
    EXPECT_TRUE(v1 == 1.0);
    EXPECT_TRUE(isnan(v2));

    /* ACT_RELU: fwd = {+Inf, 0, NaN}, drv = {1, 0, NaN} */
    EXPECT_ACT_STATUS(act_forward(fwd, special, ACT_RELU), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, special, ACT_RELU), ACT_OK);
    EXPECT_MAT_STATUS(mat_get(&v0, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, fwd, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, fwd, 0, 2), MAT_OK);
    EXPECT_TRUE(isinf(v0) && v0 > 0.0);
    EXPECT_TRUE(v1 == 0.0);
    EXPECT_TRUE(isnan(v2));
    EXPECT_MAT_STATUS(mat_get(&v0, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, drv, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, drv, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 1.0);
    EXPECT_TRUE(v1 == 0.0);
    EXPECT_TRUE(isnan(v2));

    /* ACT_SIGMOID: fwd = {1, 0, NaN}, drv = {0, 0, NaN} */
    EXPECT_ACT_STATUS(act_forward(fwd, special, ACT_SIGMOID), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, special, ACT_SIGMOID), ACT_OK);
    EXPECT_MAT_STATUS(mat_get(&v0, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, fwd, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, fwd, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 1.0);
    EXPECT_TRUE(v1 == 0.0);
    EXPECT_TRUE(isnan(v2));
    EXPECT_MAT_STATUS(mat_get(&v0, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, drv, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, drv, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 0.0);
    EXPECT_TRUE(v1 == 0.0);
    EXPECT_TRUE(isnan(v2));

    /* ACT_TANH: fwd = {1, -1, NaN}, drv = {0, 0, NaN} */
    EXPECT_ACT_STATUS(act_forward(fwd, special, ACT_TANH), ACT_OK);
    EXPECT_ACT_STATUS(act_derivative(drv, special, ACT_TANH), ACT_OK);
    EXPECT_MAT_STATUS(mat_get(&v0, fwd, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, fwd, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, fwd, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 1.0);
    EXPECT_TRUE(v1 == -1.0);
    EXPECT_TRUE(isnan(v2));
    EXPECT_MAT_STATUS(mat_get(&v0, drv, 0, 0), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v1, drv, 0, 1), MAT_OK);
    EXPECT_MAT_STATUS(mat_get(&v2, drv, 0, 2), MAT_OK);
    EXPECT_TRUE(v0 == 0.0);
    EXPECT_TRUE(v1 == 0.0);
    EXPECT_TRUE(isnan(v2));

cleanup:
    mat_free(&a);
    mat_free(&c);
    mat_free(&inf_mat);
    mat_free(&neg_inf_c);
    mat_free(&special);
    mat_free(&fwd);
    mat_free(&drv);
    return passed;
}

void run_activation_math_tests(void) {
    RUN_TEST(test_activation_identity);
    RUN_TEST(test_activation_relu);
    RUN_TEST(test_activation_sigmoid);
    RUN_TEST(test_activation_tanh);
    RUN_TEST(test_activation_numerical_gradient_check);
    RUN_TEST(test_activation_nonfinite_nan_and_inf);
}
