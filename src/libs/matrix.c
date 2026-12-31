#include "matrix.h"
#include <stdlib.h>
#include <stdckdint.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

struct Matrix {
    size_t rows, cols;
    double data[];
};


MatStatus mat_create(Matrix **out, size_t rows, size_t cols) {
    if (out == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (*out != nullptr) {
        return MAT_ERR_NOT_NULL_MATRIX;
    }
    if (rows == 0 || cols == 0) {
        return MAT_ERR_INVALID_DIM;
    }

    size_t count = 0;
    size_t data_bytes = 0;
    size_t total_bytes = 0;
    
    if (ckd_mul(&count, rows, cols) || ckd_mul(&data_bytes, count, sizeof(double)) || ckd_add(&total_bytes, sizeof(struct Matrix), data_bytes)) {
        return MAT_ERR_OVERFLOW;
    }

    Matrix *tmp;
    tmp = calloc(1, total_bytes);
    if (tmp == nullptr) {
        return MAT_ERR_OOM;
    }

    tmp->rows = rows;
    tmp->cols = cols;
    *out = tmp;

    return MAT_OK;
}

void mat_free(Matrix **m) {
    if (m == nullptr || *m == nullptr) { return; }
    free(*m);
    *m = nullptr;
}

MatStatus mat_rows(size_t *rows, const Matrix *m) {
    if (m == nullptr || rows == nullptr) {
        if (rows != nullptr) *rows = 0;
        return MAT_ERR_NULL_ARG;
    }

    *rows = m->rows;

    return MAT_OK;
}

MatStatus mat_cols(size_t *cols, const Matrix *m) {
    if (m == nullptr || cols == nullptr) {
        if (cols != nullptr) *cols = 0;
        return MAT_ERR_NULL_ARG;
    }

    *cols = m->cols;

    return MAT_OK;
}

static inline size_t mat_at(size_t cols, size_t row, size_t col) {
    return(row * cols) + col;
    
}

MatStatus mat_get(double *val, const Matrix *m, size_t row, size_t col) {
    if (m == nullptr || val == nullptr) {
        if (val != nullptr) *val = 0.0;
        return MAT_ERR_NULL_ARG;
    }
    
    if (col >= m->cols || row >= m->rows) {
        *val = 0.0;
        return MAT_ERR_OUT_OF_BOUNDS;
    }

    *val = m->data[mat_at(m->cols, row, col)];

    return MAT_OK;
}

MatStatus mat_set(double val, Matrix *m, size_t row, size_t col) {
    if (m == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (col >= m->cols || row >= m->rows) {
        return MAT_ERR_OUT_OF_BOUNDS;
    }
    if (!isfinite(val)) {
        return MAT_ERR_INF_OR_NAN;
    }

    m->data[mat_at(m->cols, row, col)] = val;

    return MAT_OK;
}

MatStatus mat_fill(double val, Matrix *m){
    if (m == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (!isfinite(val)) {
        return MAT_ERR_INF_OR_NAN;
    }

    size_t size_of_matrix = m->cols * m->rows;
    for (size_t i = 0; i < size_of_matrix; i++) {
        m->data[i] = val;
    }

    return MAT_OK;
}

MatStatus mat_copy(Matrix *restrict out, const Matrix *restrict in) {
    if (out == nullptr || in == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out == in){
        return MAT_ERR_ALIASING;
    }
    if (out->rows != in->rows || out->cols != in->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    size_t size_of_matrix = out->cols * out->rows;
    memcpy(out->data, in->data, size_of_matrix * sizeof(double));

    return MAT_OK;
}

MatStatus mat_from_array(Matrix *out, const double *src, size_t len) {
    if (out == nullptr || src == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (len != out->cols * out->rows) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    for (size_t i = 0; i < len; i++) {
        if (!isfinite(src[i])) {
            return MAT_ERR_INF_OR_NAN;
        }
    }

    memcpy(out->data, src, len * sizeof(double));

    return MAT_OK;
}

static MatStatus mat_print_separator(size_t cols) {
    if (fputc('+', stdout) == EOF) {
        return MAT_ERR_IO;
    }

    for (size_t col = 0; col < cols; col++) {
        for (size_t i = 0; i < 16; i++) {
            if (fputc('-', stdout) == EOF) {
                return MAT_ERR_IO;
            }
        }
        if (fputc('+', stdout) == EOF) {
            return MAT_ERR_IO;
        }
    }


    return fputc('\n', stdout) == EOF ? MAT_ERR_IO : MAT_OK;
}

MatStatus mat_print(const Matrix *m) {
    if (m == nullptr) {
        return MAT_ERR_NULL_ARG;
    }

    if (fprintf(stdout, "Matrix (%zu x %zu)\n", m->rows, m->cols) < 0) {
        return MAT_ERR_IO;
    }

    MatStatus status = mat_print_separator(m->cols);
    if (status != MAT_OK) {
        return status;
    }

    for (size_t row = 0; row < m->rows; row++) {
        if (fputc('|', stdout) == EOF) {
            return MAT_ERR_IO;
        }

        for (size_t col = 0; col < m->cols; col++) {
            if (fprintf(stdout, " %14.6g |", m->data[mat_at(m->cols, row, col)]) < 0) {
                return MAT_ERR_IO;
            }
        }

        if (fputc('\n', stdout) == EOF) {
            return MAT_ERR_IO;
        }
    }

    return mat_print_separator(m->cols);
}

bool mat_same_shape(const Matrix *a, const Matrix *b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return (a->cols == b->cols) && (a->rows == b->rows); 
}

MatStatus mat_add(Matrix *out, const Matrix *a, const Matrix *b) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        return MAT_ERR_NULL_ARG;
    }

    if (a->cols != b->cols || a->cols != out->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }
    if (a->rows != b->rows || a->rows != out->rows) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    size_t size_of_matrix = out->rows * out->cols;
    for (size_t i = 0; i < size_of_matrix; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }

    return MAT_OK;
}

MatStatus mat_sub(Matrix *out, const Matrix *a, const Matrix *b) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        return MAT_ERR_NULL_ARG;
    }

    if (a->cols != b->cols || a->cols != out->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }
    if (a->rows != b->rows || a->rows != out->rows) {
        return MAT_ERR_SHAPE_MISMATCH;
    }


    size_t size_of_matrix = out->rows * out->cols;
    for (size_t i = 0; i < size_of_matrix; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }

    return MAT_OK;
}

MatStatus mat_add_scalar(Matrix *m, double val) {
    if (m == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (!isfinite(val)) {
        return MAT_ERR_INF_OR_NAN;
    }

    size_t size_of_matrix = m->cols * m->rows;
    for (size_t i = 0; i < size_of_matrix; i++){
        m->data[i] += val;
    }

    return MAT_OK;
}

MatStatus mat_mul_scalar(Matrix *m, double val) {
    if (m == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (!isfinite(val)) {
        return MAT_ERR_INF_OR_NAN;
    }

    size_t size_of_matrix = m->cols * m->rows;
    for (size_t i = 0; i < size_of_matrix; i++){
        m->data[i] *= val;
    }

    return MAT_OK;
}

MatStatus mat_mul(Matrix *restrict out, const Matrix *restrict a, const Matrix *restrict b) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out == a || out == b) {
        return MAT_ERR_ALIASING;
    }
    if (a->cols != b->rows || out->rows != a->rows || b->cols != out->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    for (size_t row = 0; row < out->rows; row++) {
        for (size_t col = 0; col < out->cols; col++){
            double sum = 0.0;
            for (size_t k = 0; k < a->cols; k++) {
                sum += a->data[mat_at(a->cols, row, k)] * b->data[(mat_at(b->cols, k, col))];
            }
            out->data[mat_at(out->cols, row, col)] = sum;
        }
    }

    return MAT_OK;
}

MatStatus mat_transpose(Matrix *restrict out, const Matrix *restrict in) {
    if (out == nullptr || in == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out == in) {
        return MAT_ERR_ALIASING;
    }
    if (out->cols != in->rows || out->rows != in->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    for (size_t row = 0; row < out->rows; row++) {
        for (size_t col = 0; col < out->cols; col++) {
            out->data[mat_at(out->cols, row, col)] = in->data[mat_at(in->cols, col, row)];
        }
    }

    return MAT_OK;
}

MatStatus mat_hadamard(Matrix *out, const Matrix *a, const Matrix *b) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (b->cols != a->cols || b->cols != out->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }
    if (b->rows != a->rows || b->rows != out->rows) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    size_t size_of_matrix = out->cols * out->rows;
    for (size_t i = 0; i < size_of_matrix; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }

    return MAT_OK;
}

MatStatus mat_add_row_vec(Matrix *out, const Matrix *m, const Matrix *row_vec) {
    if (out == nullptr || m == nullptr || row_vec == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out->cols != m->cols || out->cols != row_vec->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }
    if (out->rows != m->rows || row_vec->rows != 1) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    for (size_t row = 0; row < out->rows; row++) {
        for (size_t col = 0; col < out->cols; col++) {
            out->data[mat_at(out->cols, row, col)] = m->data[mat_at(m->cols, row, col)] + row_vec->data[col];
        }
    }

    return MAT_OK;
}

MatStatus mat_apply(Matrix *out, const Matrix *in, double (*fn)(double)) {
    if (out == nullptr || in == nullptr || fn == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out->cols != in->cols) {
        return MAT_ERR_SHAPE_MISMATCH;
    }
    if (out->rows != in->rows) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    size_t size_of_matrix = out->cols * out->rows;
    for(size_t i = 0; i < size_of_matrix; i++) {
        out->data[i] = fn(in->data[i]);
    }
    
    return MAT_OK;
}

MatStatus mat_sum_rows(Matrix *out, const Matrix *in) {
    if (out == nullptr || in == nullptr) {
        return MAT_ERR_NULL_ARG;
    }
    if (out->cols != in->cols || out->rows != 1) {
        return MAT_ERR_SHAPE_MISMATCH;
    }

    for (size_t col = 0; col < in->cols; col++) {
        out->data[col] = in->data[col];
    }
    for (size_t row = 1; row < in->rows; row++) {
        for (size_t col = 0; col < in->cols; col++) {
            out->data[col] += in->data[mat_at(in->cols, row, col)];
        }
    }

    return MAT_OK;
}

const char *mat_status_str(MatStatus s) {
    switch (s) {
    case MAT_OK:
        return "ok";

    case MAT_ERR_NULL_ARG:
        return "null pointer argument";

    case MAT_ERR_INVALID_DIM:
        return "matrix dimensions must be greater than zero";

    case MAT_ERR_OVERFLOW:
        return "matrix size overflows size_t";

    case MAT_ERR_SHAPE_MISMATCH:
        return "incompatible matrix shapes for operation";

    case MAT_ERR_ALIASING:
        return "output matrix must not alias input matrix";

    case MAT_ERR_OOM:
        return "out of memory";

    case MAT_ERR_OUT_OF_BOUNDS:
        return "matrix index out of bounds";

    case MAT_ERR_INF_OR_NAN:
        return "value must be finite (not NaN or Inf)";
    
    case MAT_ERR_NOT_NULL_MATRIX:
        return "pointer must be null to create a new matrix";

    case MAT_ERR_IO:
        return "failed to write matrix to standard output";

    default:
        return "unknown matrix error";
    }
}




