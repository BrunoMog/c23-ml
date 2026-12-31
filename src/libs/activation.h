/**
 * @file activation.h
 * @brief Element-wise activation functions and their derivatives for ML layers (ISO C23).
 *
 * Operations are matrix-oriented and delegate element-wise evaluation to
 * mat_apply(). Derivatives are always evaluated with respect to the
 * pre-activation input @p z (f'(z)).
 *
 * Floating-point policy: NaN inputs are propagated rather than silently
 * swallowed; sigmoid and tanh are numerically stable across finite and
 * infinite inputs.
 *
 * Error policy: on error, @p out is left unchanged.
 */

#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "matrix.h"

/** @brief Supported activation function identifiers. */
typedef enum : int {
    ACT_IDENTITY = 0,  /**< Identity (linear): f(z) = z, f'(z) = 1. */
    ACT_RELU,          /**< Rectified Linear Unit: f(z) = max(0, z), f'(z) = 1 if z > 0 else 0. */
    ACT_SIGMOID,       /**< Logistic sigmoid: f(z) = 1 / (1 + exp(-z)), f'(z) = s * (1 - s). */
    ACT_TANH,          /**< Hyperbolic tangent: f(z) = tanh(z), f'(z) = 1 - tanh(z)^2. */
} ActivationType;

/** @brief Status codes returned by activation API operations. */
typedef enum : int {
    ACT_OK = 0,              /**< Operation succeeded. */
    ACT_ERR_NULL_ARG,        /**< Required pointer argument is null. */
    ACT_ERR_SHAPE_MISMATCH,  /**< Output and input matrix dimensions differ. */
    ACT_ERR_INVALID_TYPE,    /**< ActivationType value is not recognized. */
} ActStatus;

/**
 * @brief Returns a human-readable description for a status code.
 *
 * @param s Status code to describe.
 * @return Static null-terminated string (never null).
 */
const char *act_status_str(ActStatus s);

/**
 * @brief Returns the canonical lowercase name of an activation type.
 *
 * @param type Activation function identifier.
 * @return Static null-terminated name (or "unknown" if @p type is invalid).
 */
const char *act_name(ActivationType type);

/**
 * @brief Checks whether @p type is a supported ActivationType value.
 *
 * @param type Activation function identifier to validate.
 * @return true if @p type is valid; false otherwise.
 */
bool act_is_valid(ActivationType type);

/**
 * @brief Applies the activation function element-wise: out[i] = f(in[i]).
 *
 * Both matrices must have the same shape. In-place operation (@p out == @p in)
 * is allowed. Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param in Input matrix (typically pre-activation Z).
 * @param type Activation function to apply.
 *
 * @return ACT_OK on success.
 * @return ACT_ERR_NULL_ARG if @p out or @p in is null.
 * @return ACT_ERR_INVALID_TYPE if @p type is not a valid ActivationType.
 * @return ACT_ERR_SHAPE_MISMATCH if @p out and @p in have different dimensions.
 */
[[nodiscard]] ActStatus act_forward(Matrix *out, const Matrix *in, ActivationType type);

/**
 * @brief Evaluates the activation derivative with respect to @p z: out[i] = f'(z[i]).
 *
 * Both matrices must have the same shape. In-place operation (@p out == @p z)
 * is allowed. Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param z Pre-activation input matrix Z (not post-activation A).
 * @param type Activation function whose derivative is evaluated.
 *
 * @return ACT_OK on success.
 * @return ACT_ERR_NULL_ARG if @p out or @p z is null.
 * @return ACT_ERR_INVALID_TYPE if @p type is not a valid ActivationType.
 * @return ACT_ERR_SHAPE_MISMATCH if @p out and @p z have different dimensions.
 */
[[nodiscard]] ActStatus act_derivative(Matrix *out, const Matrix *z, ActivationType type);

#endif
