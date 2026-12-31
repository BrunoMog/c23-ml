#include "dense_layer.h"
#include <stdckdint.h>
#include <stdlib.h>
#include <math.h>

struct DenseLayer {
    size_t in_dim, out_dim;
    Matrix *weights, *bias;
    ActivationType act_type;
};


DenseStatus dense_create(DenseLayer **layer, size_t in_dim, size_t out_dim, ActivationType act_type, Rng *rng) {
    DenseStatus status = DENSE_OK;
    DenseLayer *tmp = nullptr;
    double *buf = nullptr;

    if (layer == nullptr || rng == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }
    if (*layer != nullptr) {
        return DENSE_ERR_NOT_NULL_LAYER;
    }
    if (!act_is_valid(act_type)) {
        return DENSE_ERR_INVALID_ACTIVATION;
    }
    if (in_dim == 0 || out_dim == 0 ) {
        return DENSE_ERR_INVALID_DIM;
    }
    size_t count, buf_bytes;
    if (ckd_mul(&count, in_dim, out_dim) || ckd_mul(&buf_bytes, count, sizeof(double))) {
        return DENSE_ERR_OVERFLOW;
    }

    tmp = calloc(1, sizeof(struct DenseLayer));
    if (tmp == nullptr) {
        status = DENSE_ERR_OOM;
        goto cleanup;
    }

    MatStatus ms = mat_create(&tmp->weights, in_dim, out_dim);
    if (ms != MAT_OK) {
        status = (ms == MAT_ERR_OVERFLOW) ? DENSE_ERR_OVERFLOW : DENSE_ERR_OOM;
        goto cleanup;
    }

    ms = mat_create(&tmp->bias, 1, out_dim);
    if (ms != MAT_OK) {
        status = (ms == MAT_ERR_OVERFLOW) ? DENSE_ERR_OVERFLOW : DENSE_ERR_OOM;
        goto cleanup;
    }

    buf = calloc(1, buf_bytes);
    if (buf == nullptr) {
        status = DENSE_ERR_OOM;
        goto cleanup;
    }

    RngStatus mr;
    if (act_type == ACT_RELU) {
        mr = rng_fill_normal(buf, rng, count, 0.0, sqrt(2.0 / (double)in_dim));
    }
    else {
        mr = rng_fill_normal(buf, rng, count, 0.0, sqrt(2.0 / ((double)in_dim + (double)out_dim)));
    }
    if (mr != RNG_OK) {
        status = DENSE_ERR_INTERNAL;
        goto cleanup;
    }

    ms = mat_from_array(tmp->weights, buf, count);
    if (ms != MAT_OK) {
        status = DENSE_ERR_INTERNAL;
        goto cleanup;
    }
    
    free(buf);
    buf = nullptr;

    tmp->in_dim = in_dim;
    tmp->out_dim = out_dim;
    tmp->act_type = act_type;
    *layer = tmp;

    return DENSE_OK;

    cleanup:
        free(buf);
        if (tmp != nullptr) {
            mat_free(&tmp->weights);
            mat_free(&tmp->bias);
            free(tmp);
        }
    
        return status;
}

void dense_free(DenseLayer **layer) {
    if (layer == nullptr || *layer == nullptr) { return; }
    mat_free(&((*layer)->weights));
    mat_free(&((*layer)->bias));
    free(*layer);
    *layer = nullptr;
}

DenseStatus dense_in_dim(size_t *out, const DenseLayer *layer) {
    if (out == nullptr || layer == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    *out = layer->in_dim;
    
    return DENSE_OK; 
}

DenseStatus dense_out_dim(size_t *out, const DenseLayer *layer) {
    if (out == nullptr || layer == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    *out = layer->out_dim;

    return DENSE_OK;
}

DenseStatus dense_activation(ActivationType *out, const DenseLayer *layer) {
    if (out == nullptr || layer == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    *out = layer->act_type;

    return DENSE_OK;
}

DenseStatus dense_weights(const Matrix **out, const DenseLayer *layer) {
    if (out == nullptr || layer == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    *out = layer->weights;
    return DENSE_OK;
}

DenseStatus dense_bias(const Matrix **out, const DenseLayer *layer) {
    if (out == nullptr || layer == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    *out = layer->bias;
    return DENSE_OK;
}

DenseStatus dense_set_weights(DenseLayer *layer, const Matrix *weights) {
    if (layer == nullptr || weights == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    MatStatus ms = mat_copy(layer->weights, weights);
    if (ms != MAT_OK) {
        return (ms == MAT_ERR_ALIASING) ? DENSE_ERR_ALIASING : DENSE_ERR_SHAPE_MISMATCH;
    }

    return DENSE_OK;
}

DenseStatus dense_set_bias(DenseLayer *layer, const Matrix *bias) {
    if (layer == nullptr || bias == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }

    MatStatus ms = mat_copy(layer->bias, bias);
    if (ms != MAT_OK) {
        return (ms == MAT_ERR_ALIASING) ? DENSE_ERR_ALIASING : DENSE_ERR_SHAPE_MISMATCH;
    }

    return DENSE_OK;
}

DenseStatus dense_forward(Matrix *restrict out, Matrix *restrict z_out, const DenseLayer *restrict layer, const Matrix *restrict x) {
    if (out == nullptr || layer == nullptr || x == nullptr) {
        return DENSE_ERR_NULL_ARG;
    }
    if (x == out || out == layer->weights || out == layer->bias ||
        (z_out != nullptr && (z_out == x || z_out == out || z_out == layer->weights || z_out == layer->bias))) {
        return DENSE_ERR_ALIASING;
    }

    MatStatus ms;
    ActStatus as;

    if (z_out == nullptr) {
        ms = mat_mul(out, x, layer->weights);
        if (ms != MAT_OK) {
            return DENSE_ERR_SHAPE_MISMATCH;
        }
        ms = mat_add_row_vec(out, out, layer->bias);
        if (ms != MAT_OK) {
            return DENSE_ERR_INTERNAL;
        }
        as = act_forward(out, out, layer->act_type);
        if (as != ACT_OK) {
            return DENSE_ERR_INTERNAL;
        }
    }
    else {
        if (!mat_same_shape(out, z_out)) {
            return DENSE_ERR_SHAPE_MISMATCH;
        }
        ms = mat_mul(z_out, x, layer->weights);
        if (ms != MAT_OK) {
            return DENSE_ERR_SHAPE_MISMATCH;
        }
        ms = mat_add_row_vec(z_out, z_out, layer->bias);
        if (ms != MAT_OK) {
            return DENSE_ERR_INTERNAL;
        }
        as = act_forward(out, z_out, layer->act_type);
        if (as != ACT_OK) {
            return DENSE_ERR_INTERNAL;
        }
    }

    return DENSE_OK;
}

const char *dense_status_str(DenseStatus s) {
    switch (s) {
    case DENSE_OK:
        return "ok";

    case DENSE_ERR_NULL_ARG:
        return "null pointer argument";

    case DENSE_ERR_NOT_NULL_LAYER:
        return "pointer must be null to create a new dense layer";

    case DENSE_ERR_INVALID_DIM:
        return "layer dimensions must be greater than zero";

    case DENSE_ERR_INVALID_ACTIVATION:
        return "invalid activation type";

    case DENSE_ERR_OOM:
        return "out of memory";

    case DENSE_ERR_OVERFLOW:
        return "layer allocation size overflows size_t";

    case DENSE_ERR_INTERNAL:
        return "internal dense layer error";

    case DENSE_ERR_ALIASING:
        return "output matrix must not alias input or parameter matrix";

    case DENSE_ERR_SHAPE_MISMATCH:
        return "incompatible matrix shapes for dense layer";

    default:
        return "unknown dense layer error";
    }
}

