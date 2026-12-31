/**
 * @file matrix.h
 * @brief Opaque 2D double-precision matrix module (ISO C23).
 *
 * Matrices use a contiguous row-major buffer stored via a flexible array
 * member in a single heap allocation. Every public operation validates
 * pointer and shape arguments and reports errors through @ref MatStatus.
 *
 * Floating-point policy: functions that take scalar inputs directly
 * (mat_set, mat_fill, mat_add_scalar, mat_mul_scalar) reject NaN and +/-Inf
 * with @ref MAT_ERR_INF_OR_NAN. Arithmetic operations propagate IEEE 754
 * results without scanning outputs for non-finite values.
 */

#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>

/** @brief Opaque matrix handle created by mat_create() and released by mat_free(). */
typedef struct Matrix Matrix;

/** @brief Status codes returned by matrix API operations. */
typedef enum : int {
    MAT_OK = 0,               /**< Operation succeeded. */
    MAT_ERR_NULL_ARG,         /**< Required pointer argument is null. */
    MAT_ERR_INVALID_DIM,      /**< Row or column count is zero. */
    MAT_ERR_OVERFLOW,         /**< Allocation size calculation overflows size_t. */
    MAT_ERR_SHAPE_MISMATCH,   /**< Matrix dimensions are incompatible for the operation. */
    MAT_ERR_ALIASING,         /**< Output matrix aliases an input matrix where disallowed. */
    MAT_ERR_OOM,              /**< Memory allocation failed. */
    MAT_ERR_OUT_OF_BOUNDS,    /**< Row or column index is outside matrix bounds. */
    MAT_ERR_INF_OR_NAN,       /**< Scalar input is NaN or +/-Inf. */
    MAT_ERR_NOT_NULL_MATRIX,  /**< Output handle passed to mat_create() is not null. */
    MAT_ERR_IO,               /**< Output stream write failed (mat_print). */
} MatStatus;

/**
 * @brief Returns a human-readable description for a status code.
 *
 * @param s Status code to describe.
 * @return Static null-terminated string (never null).
 */
const char *mat_status_str(MatStatus s);

/* ---------- Create / Free ---------- */

/**
 * @brief Allocates a zero-initialized rows x cols matrix.
 *
 * @param out Address of a matrix handle that must currently be null.
 *            Unchanged on error; set to the new matrix on success.
 * @param rows Number of rows (must be > 0).
 * @param cols Number of columns (must be > 0).
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out is null.
 * @return MAT_ERR_NOT_NULL_MATRIX if @p *out is not null.
 * @return MAT_ERR_INVALID_DIM if @p rows or @p cols is zero.
 * @return MAT_ERR_OVERFLOW if the total byte size overflows size_t.
 * @return MAT_ERR_OOM if calloc fails.
 */
[[nodiscard]] MatStatus mat_create(Matrix **out, size_t rows, size_t cols);

/**
 * @brief Frees a matrix and sets its handle to null.
 *
 * Safe to call with @p m == null or @p *m == null (no-op).
 *
 * @param m Address of the matrix handle to release.
 */
void mat_free(Matrix **m);

/* ---------- Management ---------- */

/**
 * @brief Reads the number of rows of a matrix.
 *
 * Sets @p *rows to 0 if @p m is null and @p rows is non-null.
 *
 * @param rows Output pointer receiving the row count.
 * @param m Matrix to query.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p rows or @p m is null.
 */
[[nodiscard]] MatStatus mat_rows(size_t *rows, const Matrix *m);

/**
 * @brief Reads the number of columns of a matrix.
 *
 * Sets @p *cols to 0 if @p m is null and @p cols is non-null.
 *
 * @param cols Output pointer receiving the column count.
 * @param m Matrix to query.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p cols or @p m is null.
 */
[[nodiscard]] MatStatus mat_cols(size_t *cols, const Matrix *m);

/**
 * @brief Reads the element at (row, col).
 *
 * Sets @p *val to 0.0 on error when @p val is non-null.
 *
 * @param val Output pointer receiving the element value.
 * @param m Matrix to read from.
 * @param row Zero-based row index.
 * @param col Zero-based column index.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p val or @p m is null.
 * @return MAT_ERR_OUT_OF_BOUNDS if @p row >= m->rows or @p col >= m->cols.
 */
[[nodiscard]] MatStatus mat_get(double *val, const Matrix *m, size_t row, size_t col);

/**
 * @brief Writes a finite value to the element at (row, col).
 *
 * Leaves @p m unchanged on error.
 *
 * @param val Finite value to store.
 * @param m Matrix to modify.
 * @param row Zero-based row index.
 * @param col Zero-based column index.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p m is null.
 * @return MAT_ERR_OUT_OF_BOUNDS if @p row >= m->rows or @p col >= m->cols.
 * @return MAT_ERR_INF_OR_NAN if @p val is NaN or +/-Inf.
 */
[[nodiscard]] MatStatus mat_set(double val, Matrix *m, size_t row, size_t col);

/**
 * @brief Fills all elements of a matrix with a finite value.
 *
 * Leaves @p m unchanged on error.
 *
 * @param val Finite value to assign to every element.
 * @param m Matrix to modify.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p m is null.
 * @return MAT_ERR_INF_OR_NAN if @p val is NaN or +/-Inf.
 */
[[nodiscard]] MatStatus mat_fill(double val, Matrix *m);

/**
 * @brief Copies all elements from @p in into @p out.
 *
 * Both matrices must have identical shapes and must not alias.
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated destination matrix.
 * @param in Source matrix.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out or @p in is null.
 * @return MAT_ERR_ALIASING if @p out == @p in.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions differ.
 */
[[nodiscard]] MatStatus mat_copy(Matrix *restrict out, const Matrix *restrict in);

/**
 * @brief Loads @p len finite elements from a row-major array @p src into @p out.
 *
 * Validates all elements for finiteness before writing, leaving @p out unchanged
 * on error.
 *
 * @param out Preallocated destination matrix.
 * @param src Row-major source array of @p len finite doubles.
 * @param len Number of elements in @p src (must equal out->rows * out->cols).
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out or @p src is null.
 * @return MAT_ERR_SHAPE_MISMATCH if @p len != out->rows * out->cols.
 * @return MAT_ERR_INF_OR_NAN if any element in @p src is NaN or +/-Inf.
 */
[[nodiscard]] MatStatus mat_from_array(Matrix *out, const double *src, size_t len);

/**
 * @brief Prints a formatted representation of a matrix to stdout.
 *
 * @param m Matrix to print.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p m is null.
 * @return MAT_ERR_IO if writing to stdout fails.
 */
[[nodiscard]] MatStatus mat_print(const Matrix *m);

/**
 * @brief Checks whether two matrices have identical dimensions.
 *
 * @param a First matrix.
 * @param b Second matrix.
 * @return true if both pointers are non-null and have equal rows and cols; false otherwise.
 */
bool mat_same_shape(const Matrix *a, const Matrix *b);

/* ---------- Math ---------- */

/**
 * @brief Computes element-wise addition: out = a + b.
 *
 * All matrices must have the same shape. In-place operation
 * (e.g. @p out == @p a, @p out == @p b, or @p a == @p b) is allowed.
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param a Left-hand operand.
 * @param b Right-hand operand.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if any argument is null.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions differ.
 */
[[nodiscard]] MatStatus mat_add(Matrix *out, const Matrix *a, const Matrix *b);

/**
 * @brief Computes element-wise subtraction: out = a - b.
 *
 * All matrices must have the same shape. In-place operation
 * (e.g. @p out == @p a, @p out == @p b, or @p a == @p b) is allowed.
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param a Left-hand operand.
 * @param b Right-hand operand.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if any argument is null.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions differ.
 */
[[nodiscard]] MatStatus mat_sub(Matrix *out, const Matrix *a, const Matrix *b);

/**
 * @brief Adds a finite scalar to every element in place: m[i] += val.
 *
 * Leaves @p m unchanged on error.
 *
 * @param m Matrix to modify in place.
 * @param val Finite scalar to add.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p m is null.
 * @return MAT_ERR_INF_OR_NAN if @p val is NaN or +/-Inf.
 */
[[nodiscard]] MatStatus mat_add_scalar(Matrix *m, double val);

/**
 * @brief Multiplies every element by a finite scalar in place: m[i] *= val.
 *
 * Leaves @p m unchanged on error.
 *
 * @param m Matrix to modify in place.
 * @param val Finite scalar factor.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p m is null.
 * @return MAT_ERR_INF_OR_NAN if @p val is NaN or +/-Inf.
 */
[[nodiscard]] MatStatus mat_mul_scalar(Matrix *m, double val);

/**
 * @brief Computes matrix multiplication: out = a * b.
 *
 * Requires a->cols == b->rows, out->rows == a->rows, and out->cols == b->cols.
 * @p out must not alias @p a or @p b (@p a == @p b is allowed for A * A).
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param a Left-hand operand.
 * @param b Right-hand operand.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if any argument is null.
 * @return MAT_ERR_ALIASING if @p out == @p a or @p out == @p b.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions are incompatible.
 */
[[nodiscard]] MatStatus mat_mul(Matrix *restrict out, const Matrix *restrict a, const Matrix *restrict b);

/**
 * @brief Computes matrix transposition: out = in^T.
 *
 * Requires out->rows == in->cols and out->cols == in->rows.
 * @p out must not alias @p in. Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param in Source matrix.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out or @p in is null.
 * @return MAT_ERR_ALIASING if @p out == @p in.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions are incompatible.
 */
[[nodiscard]] MatStatus mat_transpose(Matrix *restrict out, const Matrix *restrict in);

/**
 * @brief Computes the Hadamard (element-wise) product: out = a (*) b.
 *
 * All matrices must have the same shape. In-place operation
 * (e.g. @p out == @p a, @p out == @p b, or @p a == @p b) is allowed.
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix.
 * @param a Left-hand operand.
 * @param b Right-hand operand.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if any argument is null.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions differ.
 */
[[nodiscard]] MatStatus mat_hadamard(Matrix *out, const Matrix *a, const Matrix *b);

/**
 * @brief Adds a 1 x cols row vector to every row of @p m: out[r, c] = m[r, c] + row_vec[0, c].
 *
 * In-place operation (@p out == @p m) is allowed. Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix (same shape as @p m).
 * @param m Source matrix.
 * @param row_vec Row vector of shape 1 x m->cols.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if any argument is null.
 * @return MAT_ERR_SHAPE_MISMATCH if shapes are incompatible or @p row_vec->rows != 1.
 */
[[nodiscard]] MatStatus mat_add_row_vec(Matrix *out, const Matrix *m, const Matrix *row_vec);

/**
 * @brief Applies a unary scalar function element-wise: out[i] = fn(in[i]).
 *
 * In-place operation (@p out == @p in) is allowed. Leaves @p out unchanged on error.
 *
 * @param out Preallocated output matrix (same shape as @p in).
 * @param in Source matrix.
 * @param fn Unary callback applied to each element.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out, @p in, or @p fn is null.
 * @return MAT_ERR_SHAPE_MISMATCH if dimensions differ.
 */
[[nodiscard]] MatStatus mat_apply(Matrix *out, const Matrix *in, double (*fn)(double));

/**
 * @brief Sums all rows of @p in into a 1 x cols row vector: out[0, c] = sum_r in[r, c].
 *
 * Leaves @p out unchanged on error.
 *
 * @param out Preallocated output row vector of shape 1 x in->cols.
 * @param in Source matrix.
 *
 * @return MAT_OK on success.
 * @return MAT_ERR_NULL_ARG if @p out or @p in is null.
 * @return MAT_ERR_SHAPE_MISMATCH if @p out->rows != 1 or @p out->cols != @p in->cols.
 */
[[nodiscard]] MatStatus mat_sum_rows(Matrix *out, const Matrix *in);

#endif
