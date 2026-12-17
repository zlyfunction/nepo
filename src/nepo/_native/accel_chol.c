#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    SparseSymbolicFactorOptions sym_opts;
    SparseOpaqueSymbolicFactorization sym;
    SparseMatrixStructure struc;
    int32_t n;
    int64_t nnz;
    long *col_starts;
    int *row_indices;
} AccelSymCtx;

// Create reusable METIS symbolic Cholesky factorization from lower-triangular CSC
void* accel_chol_symbolic(int32_t n, int64_t nnz, const int64_t *col_ptr, const int32_t *row_idx) {
    AccelSymCtx *ctx = (AccelSymCtx*)calloc(1, sizeof(AccelSymCtx));
    ctx->n = n;
    ctx->nnz = nnz;
    ctx->col_starts = (long*)malloc((size_t)(n + 1) * sizeof(long));
    ctx->row_indices = (int*)malloc((size_t)nnz * sizeof(int));
    for (int32_t i = 0; i <= n; ++i) ctx->col_starts[i] = (long)col_ptr[i];
    for (int64_t i = 0; i < nnz; ++i) ctx->row_indices[i] = (int)row_idx[i];

    SparseAttributes_t attr = {0};
    attr.kind = SparseSymmetric;
    attr.triangle = SparseLowerTriangle;

    ctx->struc.rowCount = n;
    ctx->struc.columnCount = n;
    ctx->struc.columnStarts = ctx->col_starts;
    ctx->struc.rowIndices = ctx->row_indices;
    ctx->struc.attributes = attr;
    ctx->struc.blockSize = 1;

    ctx->sym_opts = _SparseDefaultSymbolicFactorOptions;
    ctx->sym_opts.orderMethod = SparseOrderMetis;

    ctx->sym = SparseFactor(SparseFactorizationCholesky, ctx->struc, ctx->sym_opts);
    if (ctx->sym.status != SparseStatusOK) {
        free(ctx->col_starts);
        free(ctx->row_indices);
        free(ctx);
        return NULL;
    }
    return (void*)ctx;
}

int32_t accel_chol_solve(void *handle, const double *vals, const double *rhs, double *sol) {
    AccelSymCtx *ctx = (AccelSymCtx*)handle;
    SparseMatrix_Double A = {
        .structure = ctx->struc,
        .data = (double*)vals
    };
    SparseNumericFactorOptions num_opts = { .control = SparseDefaultControl, .scalingMethod = SparseScalingDefault, .pivotTolerance = 0.01, .zeroTolerance = 1e-15 };
    SparseOpaqueFactorization_Double fac = SparseFactor(ctx->sym, A, num_opts);
    if (fac.status != SparseStatusOK) {
        SparseCleanup(fac);
        return (int32_t)fac.status;
    }
    DenseVector_Double b = { .count = ctx->n, .data = (double*)rhs };
    DenseVector_Double x = { .count = ctx->n, .data = sol };
    SparseSolve(fac, b, x);
    SparseCleanup(fac);
    return 0;
}

void accel_chol_free(void *handle) {
    if (!handle) return;
    AccelSymCtx *ctx = (AccelSymCtx*)handle;
    SparseCleanup(ctx->sym);
    free(ctx->col_starts);
    free(ctx->row_indices);
    free(ctx);
}
