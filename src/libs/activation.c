#include "activation.h"
#include <math.h>

typedef double (*ActivationFn)(double);

typedef struct {
    const char *name;
    ActivationFn forward;
    ActivationFn derivative;
} ActivationSpec;

static double identity_fwd(double z) {
    return z;
}

static double relu_fwd(double z) {
    return z <= 0.0 ? 0.0 : z;
}

static double sigmoid_fwd(double z) {
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    else {
        double ez = exp(z);
        return ez / (1.0 + ez);
    }
}

static double tanh_fwd(double z) {
    return tanh(z);
}

static double identity_deriv(double z) {
    if (isnan(z)) return z;
    return 1.0;
}

static double relu_deriv(double z) {
    if (isnan(z)) return z;
    return z <= 0.0 ? 0.0 : 1.0;
}

static double sigmoid_deriv(double z) {
    double s = sigmoid_fwd(z);
    return s * (1.0 - s);
}

static double tanh_deriv(double z) {
    double t = tanh(z);
    return 1.0 - (t * t);
}

static const ActivationSpec ACT_TABLE[] = {
    [ACT_IDENTITY] = {"identity", identity_fwd, identity_deriv},
    [ACT_RELU] = {"relu", relu_fwd, relu_deriv},
    [ACT_SIGMOID] = {"sigmoid", sigmoid_fwd, sigmoid_deriv},
    [ACT_TANH] = {"tanh", tanh_fwd, tanh_deriv},
};

static inline bool is_valid_type(ActivationType type) {
    return (type < 0 || (size_t)type >= sizeof(ACT_TABLE) / sizeof(ACT_TABLE[0])) ? false : true;
}

bool act_is_valid(ActivationType type) {
    return is_valid_type(type);
}

ActStatus act_forward(Matrix *out, const Matrix *in, ActivationType type) {
    if (out == nullptr || in == nullptr) {
        return ACT_ERR_NULL_ARG;
    }
    if (!is_valid_type(type)) {
        return ACT_ERR_INVALID_TYPE;
    }
    
    MatStatus s = mat_apply(out, in, ACT_TABLE[type].forward);
    if (s != MAT_OK) {
        return ACT_ERR_SHAPE_MISMATCH;
    }

    return ACT_OK;
}

ActStatus act_derivative(Matrix *out, const Matrix *z, ActivationType type) {
    if (out == nullptr || z == nullptr) {
        return ACT_ERR_NULL_ARG;
    }
    if (!is_valid_type(type)) {
        return ACT_ERR_INVALID_TYPE;
    }
    
    MatStatus s = mat_apply(out, z, ACT_TABLE[type].derivative);
    if (s != MAT_OK) {
        return ACT_ERR_SHAPE_MISMATCH;
    }

    return ACT_OK;
}

const char *act_name(ActivationType type) {
    if (!is_valid_type(type)) {
        return "unknown";
    }

    return ACT_TABLE[type].name;
}

const char *act_status_str(ActStatus s) {
    switch (s) {
    case ACT_OK:
        return "ok";

    case ACT_ERR_NULL_ARG:
        return "null pointer argument";

    case ACT_ERR_SHAPE_MISMATCH:
        return "incompatible matrix shapes for activation";

    case ACT_ERR_INVALID_TYPE:
        return "invalid activation type";

    default:
        return "unknown activation error";
    }
}

