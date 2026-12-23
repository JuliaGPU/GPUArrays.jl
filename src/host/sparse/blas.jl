# vendor library hooks for sparse arrays
#
# The sparse counterpart of host/blas.jl: GPUArrays implements LinearAlgebra's products and
# triangular solves (see linalg.jl), checks and unwraps their operands, and calls one of the
# functions below. Back-ends with a vendor library add methods for the operands it supports;
# the contract is documented in docs/src/interface.md.

"""
    GPUArrays.sparse_mv!(tA, α, A, x, β, y)

`y = α op(A) x + β y` for dense vectors `x` and `y`, like [`GPUArrays.blas_gemv!`](@ref). `tA` is
'N', 'T', 'C', or 'S'/'s' or 'H'/'h' for the upper or lower triangle of a symmetric or Hermitian
matrix. The default for GPUArrays' formats is [`GPUArrays.generic_spmv!`](@ref).

`x` can also be a sparse vector, with a sparse `A`, or a dense one with `tA` of 'N', 'T' or 'C'.
By default, a product with a sparse `A` uses a dense copy of `x`.
"""
sparse_mv!(tA, α, A::GPUSparseMatrix, x::AnyGPUVector, β, y) = generic_spmv!(y, tA, A, x, α, β)
sparse_mv!(tA, α, A, x::GPUSparseVector, β, y) = sparse_mv!(tA, α, A, densify(x), β, y)
sparse_mv!(tA, α, A::AnyGPUMatrix, x::GPUSparseVector, β, y) =
    generic_spmm!(y, tA, 'N', A, GPUSparseMatrixCSC(x), α, β)

"""
    GPUArrays.sparse_mm!(tA, tB, α, A, B, β, C)

`C = α op(A) op(B) + β C` where one of `A` and `B` is sparse, and the other one and `C` are dense
matrices, like [`GPUArrays.blas_gemm!`](@ref). The character of the sparse operand is one of those
of [`GPUArrays.sparse_mv!`](@ref); that of the dense one is 'N', 'T' or 'C'. The default for
GPUArrays' formats is [`GPUArrays.generic_spmm!`](@ref).
"""
sparse_mm!(tA, tB, α, A::GPUSparseMatrix, B::AnyGPUMatrix, β, C) =
    generic_spmm!(C, tA, tB, A, B, α, β)
sparse_mm!(tA, tB, α, A::AnyGPUMatrix, B::GPUSparseMatrix, β, C) =
    generic_spmm!(C, tA, tB, A, B, α, β)

"""
    GPUArrays.sparse_gemm(A, B)

The product of two sparse matrices, as a new matrix in the format of `A`, whose indices are
sorted and unique like those of any other. Transposed and other wrapped operands have been
materialized. The default is [`GPUArrays.generic_spgemm`](@ref). Unlike the other hooks, this one
is only called for GPUArrays' own formats.
"""
sparse_gemm(A::GPUSparseMatrix, B::GPUSparseMatrix) = generic_spgemm(A, B)

"""
    GPUArrays.sparse_sv!(uplo, tA, diag, A, x, y)
    GPUArrays.sparse_sm!(uplo, tA, diag, A, X, Y)

Solve `op(A) y = x`, or `op(A) Y = X` for matrices, with `A` triangular: stored in its `uplo`
triangle, and with a unit diagonal if `diag == 'U'`. `A` can have entries in the other triangle,
which are to be ignored. It has at least one stored entry, but what happens if one is missing on the
diagonal depends on the library. The dense `x` and `y` can be the same array. GPUArrays has no
generic implementation, so the defaults throw an error.
"""
sparse_sv!(uplo, tA, diag, A, x, y) = unsupported_solve(A, x, y)

@doc (@doc sparse_sv!)
sparse_sm!(uplo, tA, diag, A, X, Y) = unsupported_solve(A, X, Y)

@noinline function unsupported_solve(A, x, y)
    msg = """triangular solves are not supported for $(summary(A)) and $(eltype(x)) right-hand sides stored in $(eltype(y)).
             GPUArrays only supports them through a vendor library."""
    if A isa GPUSparseMatrixCompressed && pointer_type(A) != indtype(A)
        S = "$(nameof(typeof(A))){$(eltype(A)),$(indtype(A))}"
        msg *= "\nThe matrix has $(pointer_type(A)) pointers and $(indtype(A)) indices, which vendor libraries may not support. `$S(A)` converts the pointers to $(indtype(A))."
    end
    throw(ArgumentError(msg))
end
