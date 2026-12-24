#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>

typedef struct Matrix Matrix;

typedef enum : int {
    MAT_OK = 0,
    MAT_ERR_NULL_ARG,
    MAT_ERR_INVALID_DIM,
    MAT_ERR_OVERFLOW,
    MAT_ERR_SHAPE_MISMATCH,
    MAT_ERR_ALIASING,
    MAT_ERR_OOM,
    MAT_ERR_OUT_OF_BOUNDS,
    MAT_ERR_INF_OR_NAN,
} MatStatus;

const char *mat_status_str(MatStatus s);

// create/free op

[[nodiscard]] MatStatus mat_create(Matrix **out, size_t  rows, size_t cols);

void mat_free(Matrix **m);

// management op

[[nodiscard]] MatStatus mat_rows(size_t *rows, Matrix *m);

[[nodiscard]] MatStatus mat_cols(size_t *cols, Matrix *m);

[[nodiscard]] MatStatus mat_get(double *val, const Matrix *m, size_t row, size_t col);

[[nodiscard]] MatStatus mat_set(double val, Matrix *m, size_t row, size_t col);

[[nodiscard]] MatStatus mat_fill(double val, Matrix *m);

[[nodiscard]] MatStatus mat_copy(Matrix *restrict out, const Matrix *restrict input);

// math op

[[nodiscard]] MatStatus mat_add(Matrix *out, const Matrix *a, const Matrix *b);

[[nodiscard]] MatStatus mat_sub(Matrix *out, const Matrix *a, const Matrix *b);

[[nodiscard]] MatStatus mat_add_scale(Matrix *m, double val);

[[nodiscard]] MatStatus mat_mul_scale(Matrix *m, double val);

[[nodiscard]] MatStatus mat_mul(Matrix *restrict out, const Matrix *restrict a, const Matrix *restrict b);

[[nodiscard]] MatStatus mat_transpose(Matrix *restrict out, const Matrix *restrict input);

[[nodiscard]] MatStatus mat_hadamard(Matrix *out, const Matrix *a, const Matrix *b);

#endif