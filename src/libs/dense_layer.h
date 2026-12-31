/**
 * @file dense_layer.h
 * @brief Opaque fully connected (dense) neural network layer (ISO C23).
 *
 * Stores persistent layer parameters: weight matrix @c W of shape
 * @c in_dim x @c out_dim, bias row vector @c b of shape @c 1 x @c out_dim,
 * and an @ref ActivationType.
 *
 * Forward computation follows the row-batch convention:
 *   Z = X * W + b,  A = f(Z)
 * where @c X has shape @c n x @c in_dim and @c A, @c Z have shape @c n x @c out_dim.
 *
 * Weight initialization in dense_create():
 * - He / Kaiming normal N(0, sqrt(2 / in_dim)) for @ref ACT_RELU.
 * - Xavier / Glorot normal N(0, sqrt(2 / (in_dim + out_dim))) for other activations.
 * - Bias initialized to 0.0.
 *
 * Error policy: on error, output pointers/matrices and external RNG state
 * are left unchanged.
 */

#ifndef DENSE_LAYER_H
#define DENSE_LAYER_H

#include <stddef.h>
#include "activation.h"
#include "matrix.h"
#include "rng.h"

/** @brief Opaque dense layer handle created by dense_create() and released by dense_free(). */
typedef struct DenseLayer DenseLayer;

/** @brief Status codes returned by dense layer API operations. */
typedef enum : int {
    DENSE_OK = 0,                  /**< Operation succeeded. */
    DENSE_ERR_NULL_ARG,            /**< Required pointer argument is null. */
    DENSE_ERR_NOT_NULL_LAYER,      /**< Output handle passed to dense_create() is not null. */
    DENSE_ERR_INVALID_DIM,         /**< Input or output dimension is zero. */
    DENSE_ERR_INVALID_ACTIVATION,  /**< ActivationType value is not recognized. */
    DENSE_ERR_OOM,                 /**< Memory allocation failed. */
    DENSE_ERR_OVERFLOW,            /**< Weight count or byte size overflows size_t. */
    DENSE_ERR_INTERNAL,            /**< Unexpected internal invariant violation. */
    DENSE_ERR_ALIASING,            /**< Output matrix aliases an input or internal parameter matrix. */
    DENSE_ERR_SHAPE_MISMATCH,      /**< Matrix dimensions are incompatible with the layer. */
} DenseStatus;

/**
 * @brief Returns a human-readable description for a status code.
 *
 * @param s Status code to describe.
 * @return Static null-terminated string (never null).
 */
const char *dense_status_str(DenseStatus s);

/* ---------- Create / Free ---------- */

/**
 * @brief Allocates and initializes a new dense layer.
 *
 * Validates all arguments and allocates all buffers before drawing from @p rng,
 * leaving @p *layer and @p rng unchanged on error.
 *
 * @param layer Address of a layer handle that must currently be null.
 * @param in_dim Number of input features (must be > 0).
 * @param out_dim Number of output units (must be > 0).
 * @param act_type Activation function applied after the affine transform.
 * @param rng Deterministic RNG used for He/Xavier weight initialization (required).
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p layer or @p rng is null.
 * @return DENSE_ERR_NOT_NULL_LAYER if @p *layer is not null.
 * @return DENSE_ERR_INVALID_ACTIVATION if @p act_type is invalid.
 * @return DENSE_ERR_INVALID_DIM if @p in_dim or @p out_dim is zero.
 * @return DENSE_ERR_OVERFLOW if allocation size overflows size_t.
 * @return DENSE_ERR_OOM if memory allocation fails.
 * @return DENSE_ERR_INTERNAL on unexpected internal failure.
 */
[[nodiscard]] DenseStatus dense_create(
    DenseLayer **layer,
    size_t in_dim,
    size_t out_dim,
    ActivationType act_type,
    Rng *rng
);

/**
 * @brief Frees a dense layer and its internal matrices, setting its handle to null.
 *
 * Safe to call with @p layer == null or @p *layer == null (no-op).
 *
 * @param layer Address of the layer handle to release.
 */
void dense_free(DenseLayer **layer);

/* ---------- Inspection & Parameter Access ---------- */

/**
 * @brief Reads the input dimension (in_dim) of a dense layer.
 *
 * @param out Output pointer receiving @c in_dim.
 * @param layer Layer to query.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out or @p layer is null.
 */
[[nodiscard]] DenseStatus dense_in_dim(size_t *out, const DenseLayer *layer);

/**
 * @brief Reads the output dimension (out_dim) of a dense layer.
 *
 * @param out Output pointer receiving @c out_dim.
 * @param layer Layer to query.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out or @p layer is null.
 */
[[nodiscard]] DenseStatus dense_out_dim(size_t *out, const DenseLayer *layer);

/**
 * @brief Reads the activation function type of a dense layer.
 *
 * @param out Output pointer receiving the @ref ActivationType.
 * @param layer Layer to query.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out or @p layer is null.
 */
[[nodiscard]] DenseStatus dense_activation(ActivationType *out, const DenseLayer *layer);

/**
 * @brief Borrows a read-only pointer to the internal weights matrix (in_dim x out_dim).
 *
 * Ownership remains with @p layer; do not call mat_free() on the returned pointer.
 *
 * @param out Output pointer receiving the borrowed weights matrix pointer.
 * @param layer Layer to query.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out or @p layer is null.
 */
[[nodiscard]] DenseStatus dense_weights(const Matrix **out, const DenseLayer *layer);

/**
 * @brief Borrows a read-only pointer to the internal bias row vector (1 x out_dim).
 *
 * Ownership remains with @p layer; do not call mat_free() on the returned pointer.
 *
 * @param out Output pointer receiving the borrowed bias matrix pointer.
 * @param layer Layer to query.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out or @p layer is null.
 */
[[nodiscard]] DenseStatus dense_bias(const Matrix **out, const DenseLayer *layer);

/**
 * @brief Replaces the layer's weights by copying from @p weights (in_dim x out_dim).
 *
 * Leaves the layer unchanged on error.
 *
 * @param layer Layer to update.
 * @param weights Source matrix of shape @c in_dim x @c out_dim (must not alias internal weights).
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p layer or @p weights is null.
 * @return DENSE_ERR_ALIASING if @p weights aliases @p layer's internal weights.
 * @return DENSE_ERR_SHAPE_MISMATCH if dimensions do not match @c in_dim x @c out_dim.
 */
[[nodiscard]] DenseStatus dense_set_weights(DenseLayer *layer, const Matrix *weights);

/**
 * @brief Replaces the layer's bias by copying from @p bias (1 x out_dim).
 *
 * Leaves the layer unchanged on error.
 *
 * @param layer Layer to update.
 * @param bias Source row vector of shape @c 1 x @c out_dim (must not alias internal bias).
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p layer or @p bias is null.
 * @return DENSE_ERR_ALIASING if @p bias aliases @p layer's internal bias.
 * @return DENSE_ERR_SHAPE_MISMATCH if dimensions do not match @c 1 x @c out_dim.
 */
[[nodiscard]] DenseStatus dense_set_bias(DenseLayer *layer, const Matrix *bias);

/* ---------- Forward Pass ---------- */

/**
 * @brief Computes the dense layer forward pass: Z = X * W + b, A = f(Z).
 *
 * Performs zero heap allocations. When @p z_out is null (inference mode),
 * computes directly in @p out. When @p z_out is non-null (training mode),
 * stores the pre-activation @c Z in @p z_out and the activated output @c A in @p out.
 *
 * Output matrices @p out and @p z_out must not alias @p x, each other, or the
 * layer's internal parameter matrices. Leaves @p out and @p z_out unchanged on error.
 *
 * @param out Preallocated output matrix of shape @c n x @c out_dim receiving @c A.
 * @param z_out Optional preallocated matrix of shape @c n x @c out_dim receiving @c Z (may be null).
 * @param layer Layer providing weights, bias, and activation.
 * @param x Input batch matrix of shape @c n x @c in_dim.
 *
 * @return DENSE_OK on success.
 * @return DENSE_ERR_NULL_ARG if @p out, @p layer, or @p x is null.
 * @return DENSE_ERR_ALIASING if disallowed pointer aliasing is detected.
 * @return DENSE_ERR_SHAPE_MISMATCH if @p x, @p out, or @p z_out have incompatible shapes.
 * @return DENSE_ERR_INTERNAL on unexpected internal failure.
 */
[[nodiscard]] DenseStatus dense_forward(
    Matrix *restrict out,
    Matrix *restrict z_out,
    const DenseLayer *restrict layer,
    const Matrix *restrict x
);

#endif
