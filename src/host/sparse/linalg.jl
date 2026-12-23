# products of sparse and dense arrays
#
# LinearAlgebra reduces products with transposed, adjoint, Symmetric and Hermitian operands
# to its storage-level `mul!(C, tA, [tB,] A, B, α, β)`, where a character describes each
# operand: 'N', 'T', 'C', and 'S'/'s' or 'H'/'h' for the upper or lower triangle of a
# Symmetric or Hermitian matrix. The methods for sparse operands (below) check those and
# call the hooks in blas.jl, which default to the generic implementations in this file.
#
# Every generic product is a gather over a compressed layout of the sparse operand, deterministic
# and valid for every element type. Transposed operands (Aᵀx for CSR, Ax for CSC) regroup
# the matrix first; an atomic scatter driven directly by the stored layout would avoid that.

# the element type to accumulate products in: Float16 loses too much precision
product_accumulator(::Type{T}) where {T} = T
product_accumulator(::Type{Float16}) = Float32
product_accumulator(::Type{ComplexF16}) = ComplexF32
product_accumulator(Ta::Type, Tb::Type) = Base.promote_op(LinearAlgebra.matprod, Ta, Tb)
function product_accumulator(Ta::Type{<:Number}, Tb::Type{<:Number})
    T = typeof(zero(Ta) * zero(Tb) + zero(Ta) * zero(Tb))
    return product_accumulator(T)
end

# An operand's element in the type that products are accumulated in. If one of the operands has
# blocks as elements, that is not the type of its own elements, so these are used as they are.
@inline accumulated(::Type{T}, v::Number) where {T<:Number} = T(v)
@inline accumulated(::Type, v) = v

## the operands

# The CSR buffers (pointers, indices, values) of `op(A)` for `t` in 'N', 'T' and 'C', with
# the elements as in `A`: `value_op` is left to the kernel. Buffers of `A` itself are borrowed,
# others are temporary.
csr_operand(A::GPUSparseMatrixCSR, t::AbstractChar) =
    t == 'N' ? sparse_buffers(A) : sparse_buffers(GPUSparseMatrixCSC(A))
csr_operand(A::GPUSparseMatrixCSC, t::AbstractChar) =
    t == 'N' ? sparse_buffers(GPUSparseMatrixCSR(A)) : sparse_buffers(A)
function csr_operand(A::GPUSparseMatrixCOO, t::AbstractChar)
    t == 'N' || return csr_operand(GPUSparseMatrixCSC(A), t)
    # a COO matrix is a CSR matrix with explicit row indices
    return compress(A.rowInd, size(A, 1)), A.colInd, A.nzVal
end

# The CSC buffers of `op(A)`, which are the CSR buffers of its transpose. `value_op` is again
# left to the kernel.
csc_operand(A::GPUSparseMatrix, t::AbstractChar) = csr_operand(A, t == 'N' ? 'T' : 'N')

# LinearAlgebra's characters for Symmetric and Hermitian operands combine two terms: the
# triangle of `A` that the wrapper uses, and the transpose (or adjoint) of that triangle
# without the diagonal. Each term is an operand character for the kernels, and a selection
# of the entries of `op(A)` by their position.
function operand_terms(t::AbstractChar)
    t in ('N', 'T', 'C') && return ((t, all_entries),)
    t == 'S' && return (('N', upper_entries), ('T', strict_lower_entries))
    t == 's' && return (('N', lower_entries), ('T', strict_upper_entries))
    t == 'H' && return (('N', upper_hermitian_entries), ('C', strict_lower_entries))
    t == 'h' && return (('N', lower_hermitian_entries), ('C', strict_upper_entries))
    throw(ArgumentError("unsupported operand character '$t'"))
end

# the contribution of a stored entry `v` at `(i, j)`, as selected by a term
all_entries(i, j, v) = v
upper_entries(i, j, v) = j >= i ? v : zero(v)
lower_entries(i, j, v) = j <= i ? v : zero(v)
strict_upper_entries(i, j, v) = j > i ? v : zero(v)
strict_lower_entries(i, j, v) = j < i ? v : zero(v)
# the diagonal of a Hermitian matrix is real
upper_hermitian_entries(i, j, v) = j > i ? v : j == i ? oftype(v, real(v)) : zero(v)
lower_hermitian_entries(i, j, v) = j < i ? v : j == i ? oftype(v, real(v)) : zero(v)

entry_selected(::typeof(all_entries), i, j) = true
entry_selected(::Union{typeof(upper_entries),typeof(upper_hermitian_entries)}, i, j) = j >= i
entry_selected(::Union{typeof(lower_entries),typeof(lower_hermitian_entries)}, i, j) = j <= i
entry_selected(::typeof(strict_upper_entries), i, j) = j > i
entry_selected(::typeof(strict_lower_entries), i, j) = j < i

# the selection of the same entries by their position `(j, i)` in the transpose
transposed_entries(::typeof(all_entries)) = all_entries
transposed_entries(::typeof(upper_entries)) = lower_entries
transposed_entries(::typeof(lower_entries)) = upper_entries
transposed_entries(::typeof(strict_upper_entries)) = strict_lower_entries
transposed_entries(::typeof(strict_lower_entries)) = strict_upper_entries
transposed_entries(::typeof(upper_hermitian_entries)) = lower_hermitian_entries
transposed_entries(::typeof(lower_hermitian_entries)) = upper_hermitian_entries


## kernels

# the sum over the entries `v` of row `i` that the `terms` of a compressed operand select, of
# their `product(v, l)` with the dense operand's element for column `l`
@inline add_terms(acc, i, product, ::Tuple{}) = acc
@inline function add_terms(acc::T, i, product::P, terms::Tuple) where {T,P}
    (ptr, ind, val), entry, valop = first(terms)
    for k in @inbounds(ptr[i]):@inbounds(ptr[i+1] - one(eltype(ptr)))
        l = @inbounds ind[k]
        entry_selected(entry, i, l) || continue
        acc += product(accumulated(T, entry(i, l, valop(@inbounds val[k]))), l)
    end
    return add_terms(acc, i, product, Base.tail(terms))
end

# the output is write-only when β is zero, so that it may hold NaN
@inline scaled_output(α, acc, β, C, I...) =
    iszero(β) ? α * acc : α * acc + β * @inbounds(C[I...])

# y = α op(A) x + β y, one thread per row of op(A), in CSR layout
@kernel function csr_matvec_kernel(y, terms, x, α, β, ::Type{T}) where {T}
    i = @index(Global, Linear)
    if i <= length(y)
        acc = add_terms(zero(T), i, (v, l) -> v * accumulated(T, @inbounds x[l]), terms)
        @inbounds y[i] = scaled_output(α, acc, β, y, i)
    end
end

# C = α op(A) op(B) + β C with a sparse op(A) in CSR layout, one thread per element of C
@kernel function csr_matmat_kernel(C, terms, B, α, β, tB::Char, ::Type{T}) where {T}
    i, j = @index(Global, NTuple)
    if i <= size(C, 1) && j <= size(C, 2)
        dense(l) = tB == 'N' ? @inbounds(B[l, j]) :
                   tB == 'T' ? @inbounds(B[j, l]) : conj(@inbounds(B[j, l]))
        acc = add_terms(zero(T), i, (v, l) -> v * accumulated(T, dense(l)), terms)
        @inbounds C[i, j] = scaled_output(α, acc, β, C, i, j)
    end
end

# C = α op(A) op(B) + β C with a sparse op(B) in CSC layout, one thread per element of C, which
# can be a vector. Consecutive threads work down a column of C, reading a column of op(A) if it
# is not transposed, so that the dense accesses coalesce.
@kernel function csc_matmat_kernel(C, A, terms, α, β, tA::Char, ::Type{T}) where {T}
    i, j = @index(Global, NTuple)
    if i <= size(C, 1) && j <= size(C, 2)
        dense(l) = tA == 'N' ? @inbounds(A[i, l]) :
                   tA == 'T' ? @inbounds(A[l, i]) : conj(@inbounds(A[l, i]))
        acc = add_terms(zero(T), j, (v, l) -> accumulated(T, dense(l)) * v, terms)
        @inbounds C[i, j] = scaled_output(α, acc, β, C, i, j)
    end
end

## generic implementations

# the dimensions of the result and of the operands of a product, as matrices
function check_product_dims(C::Dims, A::Dims, B::Dims)
    mat(sz) = (sz[1], get(sz, 2, 1))
    C, A, B = mat(C), mat(A), mat(B)
    A[2] == B[1] ||
        throw(DimensionMismatch("A has dimensions $A, B has dimensions $B"))
    C == (A[1], B[2]) ||
        throw(DimensionMismatch("C has dimensions $C, needs $((A[1], B[2]))"))
    return
end
op_size(A, t::AbstractChar) = t in ('T', 'C') ? reverse(size(A)) : size(A)
# (the transpose of a block can be of another type)
op_eltype(A, t::AbstractChar) =
    eltype(A) <: Number ? eltype(A) : Base.promote_op(value_op(t, eltype(A)), eltype(A))

# C = β C, treating C as write-only when β is zero
scale!(C, β) = iszero(β) ? fill!(C, zero(eltype(C))) : (C .*= β; C)

@kernel function materialize_symmetric_kernel(out, B, upper::Bool, hermitian::Bool)
    i, j = @index(Global, NTuple)
    if i <= size(out, 1) && j <= size(out, 2)
        # the triangle of `B` that holds the values
        stored = upper ? i <= j : i >= j
        v = stored ? @inbounds(B[i, j]) : @inbounds(B[j, i])
        if hermitian
            v = i == j ? oftype(v, real(v)) : stored ? v : conj(v)
        end
        @inbounds out[i, j] = v
    end
end

# The other triangle of a symmetric matrix with blocks as elements has their transposes, and the
# blocks on its diagonal are symmetric themselves, which is not implemented.
check_symmetric_eltype(::Type{<:Number}) = nothing
check_symmetric_eltype(::Type{T}) where {T} =
    throw(ArgumentError("Symmetric and Hermitian matrices of $T elements are not supported"))

# (LinearAlgebra's `*` would first allocate an output, for which it can't determine an eltype)
Base.:(*)(A::Union{Symmetric{<:Any,<:AbstractGPUSparseMatrix{<:AbstractArray}},
                   Hermitian{<:Any,<:AbstractGPUSparseMatrix{<:AbstractArray}}}, ::AbstractGPUVector) =
    check_symmetric_eltype(eltype(parent(A)))

# A transposed dense operand with blocks as elements is materialized, so that the kernels only
# have to deal with the transposition of numbers.
transposed_operand(B, t::AbstractChar) =
    t == 'N' || eltype(B) <: Number ? (B, t) : (value_op(t, eltype(B)).(permutedims(B)), 'N')

# A dense operand wrapped in Symmetric or Hermitian is materialized; the kernels only index
# dense operands as they are, transposed, or adjoint.
dense_operand(A::AbstractGPUSparseMatrix, t::AbstractChar) = A, t
function dense_operand(B, t::AbstractChar)
    is_symmetric_char(t) || return B, t
    check_symmetric_eltype(eltype(B))
    out = similar(B, eltype(B), size(B))
    materialize_symmetric_kernel(get_backend(out))(out, B, t in ('S', 'H'), t in ('H', 'h');
                                                   ndrange=size(out))
    return out, 'N'
end

"""
    GPUArrays.generic_spmv!(y, tA, A, x, α, β)

The portable implementation of [`GPUArrays.sparse_mv!`](@ref), with the same contract. Back-ends
can call it when their vendor library does not support an operation.
"""
function generic_spmv!(y::AnyGPUVector, tA::AbstractChar, A::GPUSparseMatrix,
                       x::AnyGPUVector, α::Number, β::Number)
    T = product_accumulator(op_eltype(A, tA), eltype(x))
    csr_matvec_kernel(get_backend(y))(y, csr_terms(A, tA), x, α, β, T; ndrange=length(y))
    return y
end

"""
    GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β)

The portable implementation of [`GPUArrays.sparse_mm!`](@ref), with the same contract. Back-ends
can call it when their vendor library does not support an operation. If `B` is sparse with a
single column, `C` can be a vector.
"""
function generic_spmm!(C::AnyGPUMatrix, tA::AbstractChar, tB::AbstractChar,
                       A::GPUSparseMatrix, B::AnyGPUMatrix, α::Number, β::Number)
    B, tB = transposed_operand(B, tB)
    T = product_accumulator(op_eltype(A, tA), eltype(B))
    csr_matmat_kernel(get_backend(C))(C, csr_terms(A, tA), B, α, β, Char(tB), T; ndrange=size(C))
    return C
end
function generic_spmm!(C::Union{AnyGPUVector,AnyGPUMatrix}, tA::AbstractChar, tB::AbstractChar,
                       A::AnyGPUMatrix, B::GPUSparseMatrix, α::Number, β::Number)
    A, tA = transposed_operand(A, tA)
    T = product_accumulator(eltype(A), op_eltype(B, tB))
    csc_matmat_kernel(get_backend(C))(C, A, csc_terms(B, tB), α, β, Char(tA), T;
                                      ndrange=(size(C, 1), size(C, 2)))
    return C
end

# the terms of `op(A)` for the kernels, with the buffers of `op(A)` in CSR or in CSC layout. In
# the latter the major index is the column, so the selection by position is transposed.
function csr_terms(A, tA)
    is_symmetric_char(tA) && check_symmetric_eltype(eltype(A))
    map(((t, entry),) -> (csr_operand(A, t), entry, value_op(t, eltype(A))), operand_terms(tA))
end
function csc_terms(B, tB)
    is_symmetric_char(tB) && check_symmetric_eltype(eltype(B))
    map(((t, entry),) -> (csc_operand(B, t), transposed_entries(entry), value_op(t, eltype(B))),
        operand_terms(tB))
end


## LinearAlgebra integration

# These apply to every sparse format, so that back-ends only need to add methods to the hooks
# for the formats that GPUArrays does not implement.

is_symmetric_char(t::AbstractChar) = t in ('S', 's', 'H', 'h')

function check_product(C, tA, tB, A, B)
    (C === A || C === B) && throw(ArgumentError("the output of a product must not be aliased with an input"))
    is_symmetric_char(tA) && LinearAlgebra.checksquare(A)
    is_symmetric_char(tB) && LinearAlgebra.checksquare(B)
    check_product_dims(size(C), op_size(A, tA), op_size(B, tB))
end

# Without contributions from the product, `C` is only scaled. As for dense arrays, this
# includes a zero α, so that Infs and NaNs in the operands do not matter.
is_empty_product(α, A, B) = iszero(α) || operand_isempty(A) || operand_isempty(B)
operand_isempty(A::AbstractGPUSparseArray) = nnz(A) == 0
operand_isempty(A) = isempty(A)

function LinearAlgebra.mul!(C::AnyGPUVector, tA::AbstractChar, A::AbstractGPUSparseMatrix,
                            B::AnyGPUVector, α::Number, β::Number)
    sparse_product!(C, tA, A, B, α, β)
end
function LinearAlgebra.mul!(C::AnyGPUVector, tA::AbstractChar,
                            A::Union{AbstractGPUSparseMatrix,AnyGPUMatrix}, B::GPUSparseVector,
                            α::Number, β::Number)
    sparse_product!(C, tA, A, B, α, β)
end
function sparse_product!(C, tA, A, B, α, β)
    check_product(C, tA, 'N', A, B)
    isempty(C) && return C
    is_empty_product(α, A, B) && return scale!(C, β)
    A, tA = dense_operand(A, Char(tA))
    T = eltype(C)
    sparse_mv!(tA, blas_scalar(T, α), A, B, blas_scalar(T, β), C)
    return C
end

function LinearAlgebra.mul!(C::AnyGPUMatrix, tA::AbstractChar, tB::AbstractChar,
                            A::AbstractGPUSparseMatrix, B::AnyGPUMatrix, α::Number, β::Number)
    sparse_product!(C, tA, tB, A, B, α, β)
end
function LinearAlgebra.mul!(C::AnyGPUMatrix, tA::AbstractChar, tB::AbstractChar,
                            A::AnyGPUMatrix, B::AbstractGPUSparseMatrix, α::Number, β::Number)
    sparse_product!(C, tA, tB, A, B, α, β)
end
function sparse_product!(C, tA, tB, A, B, α, β)
    check_product(C, tA, tB, A, B)
    isempty(C) && return C
    is_empty_product(α, A, B) && return scale!(C, β)
    A, tA = dense_operand(A, Char(tA))
    B, tB = dense_operand(B, Char(tB))
    T = eltype(C)
    sparse_mm!(tA, tB, blas_scalar(T, α), A, B, blas_scalar(T, β), C)
    return C
end

# Julia < 1.13 dispatches on the non-public `generic_matvecmul!` and `generic_matmatmul!`
# instead, as for dense arrays (see `linalg.jl`)
@static if VERSION < v"1.13.0-rc4"
    for (TC, TA, TB) in ((:AnyGPUMatrix, :AbstractGPUSparseMatrix, :AnyGPUMatrix),
                         (:AnyGPUMatrix, :AnyGPUMatrix, :AbstractGPUSparseMatrix),
                         (:GPUSparseMatrix, :GPUSparseMatrix, :GPUSparseMatrix),
                         (:AnyGPUMatrix, :GPUSparseMatrix, :GPUSparseMatrix))
        @eval begin
            LinearAlgebra.generic_matmatmul!(C::$TC, tA::AbstractChar, tB::AbstractChar,
                                             A::$TA, B::$TB, a::Number, b::Number) =
                LinearAlgebra.mul!(C, tA, tB, A, B, a, b)
            LinearAlgebra.generic_matmatmul!(C::$TC, tA::AbstractChar, tB::AbstractChar,
                                             A::$TA, B::$TB, _add::MulAddMul=MulAddMul()) =
                LinearAlgebra.mul!(C, tA, tB, A, B, _add.alpha, _add.beta)
        end
    end
    for (TA, TB) in ((:AbstractGPUSparseMatrix, :AnyGPUVector),
                     (:(Union{AbstractGPUSparseMatrix,AnyGPUMatrix}), :GPUSparseVector))
        @eval begin
            LinearAlgebra.generic_matvecmul!(C::AnyGPUVector, tA::AbstractChar, A::$TA, B::$TB,
                                             a::Number, b::Number) =
                LinearAlgebra.mul!(C, tA, A, B, a, b)
            LinearAlgebra.generic_matvecmul!(C::AnyGPUVector, tA::AbstractChar, A::$TA, B::$TB,
                                             _add::MulAddMul=MulAddMul()) =
                LinearAlgebra.mul!(C, tA, A, B, _add.alpha, _add.beta)
        end
    end
end

# LinearAlgebra allocates the result of a product like its second operand, which gives a
# sparse destination for dense × sparse
const SparseOperand{S} = Union{S, Transpose{<:Any,<:S}, Adjoint{<:Any,<:S},
                               Symmetric{<:Any,<:S}, Hermitian{<:Any,<:S}}
const GPUSparseMatrixOperand = SparseOperand{GPUSparseMatrix}
function Base.:(*)(A::AnyGPUMatrix, B::SparseOperand{AbstractGPUSparseMatrix})
    T = Base.promote_op(LinearAlgebra.matprod, eltype(A), eltype(B))
    return mul!(similar(A, T, (size(A, 1), size(B, 2))), A, B)
end

densify(x::GPUSparseVector) = copyto!(similar(x.nzVal, eltype(x), length(x)), x)

# like dense × sparse, LinearAlgebra would allocate a sparse destination
function Base.:(*)(A::Union{AnyGPUMatrix,SparseOperand{AbstractGPUSparseMatrix}}, x::GPUSparseVector)
    T = Base.promote_op(LinearAlgebra.matprod, eltype(A), eltype(x))
    return mul!(similar(x.nzVal, T, size(A, 1)), A, x)
end


## sparse × sparse

# the number of products every stored entry `A[i, l]` contributes: the length of row `l`
# of `B`
@kernel function spgemm_counts_kernel(counts, Aind, Bptr)
    e = @index(Global, Linear)
    if e <= length(counts)
        l = @inbounds Aind[e]
        @inbounds counts[e] = Int64(Bptr[l+1]) - Int64(Bptr[l])
    end
end

# every thread computes one product `A[i, l] * B[l, j]`, finding its entry of `A` by binary
# search over the running total of the counts
@kernel function spgemm_expand_kernel(I, J, V, offsets, Arow, Aind, Aval, Bptr, Bind, Bval)
    p = @index(Global, Linear)
    if p <= length(I)
        e = searchsortedfirst(offsets, Int64(p))
        q = p - (e == 1 ? 0 : @inbounds(offsets[e-1]))
        l = @inbounds Aind[e]
        k = @inbounds(Bptr[l]) + q - 1
        @inbounds I[p] = Arow[e]
        @inbounds J[p] = Bind[k]
        @inbounds V[p] = accumulated(eltype(V), Aval[e]) * accumulated(eltype(V), Bval[k])
    end
end

"""
    GPUArrays.generic_spgemm(A, B)

The portable implementation of [`GPUArrays.sparse_gemm`](@ref), for operands of any format, by
expansion, sorting and compression (ESC): every product of a stored entry of `A` with one
of `B` is materialized, then the products are summed per coordinate as in
`sparse(I, J, V, m, n, +)`. The memory needed grows with the number of products; hash-based
accumulation with atomic insertion would avoid materializing all of them.
"""
function generic_spgemm(A::GPUSparseMatrix, B::GPUSparseMatrix)
    m, n = size(A, 1), size(B, 2)
    T = Base.promote_op(LinearAlgebra.matprod, eltype(A), eltype(B))
    Ti = promote_type(indtype(A), indtype(B))
    Tp = promote_type(pointer_type(A), pointer_type(B))
    Aptr, Aind, Aval = csr_operand(A, 'N')
    Bptr, Bind, Bval = csr_operand(B, 'N')
    Arow = expand_ptr(Aptr, length(Aval), eltype(Aind))

    counts = similar(Aval, Int64, length(Aval))
    spgemm_counts_kernel(get_backend(counts))(counts, Aind, Bptr; ndrange=length(counts))
    offsets = accumulate(+, counts)
    free_buffer!(counts)
    total = Int(@allowscalar offsets[end])

    I = similar(Aind, Ti, total)
    J = similar(Aind, Ti, total)
    V = similar(Aval, product_accumulator(eltype(A), eltype(B)), total)
    spgemm_expand_kernel(get_backend(V))(I, J, V, offsets, Arow, Aind, Aval, Bptr, Bind, Bval;
                                         ndrange=total)
    free_buffer!(offsets)
    free_buffer!(Arow)
    C = assemble_matrix(I, J, V, m, n, +, matrix_format(A), Ti, Tp)
    return eltype(C) == T ? C : with_eltypes(C, T)
end

# a sparse operand without a lazy wrapper
function materialize(S::Symmetric{<:Any,<:GPUSparseMatrix})
    A = parent(S)
    check_symmetric_eltype(eltype(A))
    T = S.uplo == 'U' ? triu(A) : tril(A)
    strict = S.uplo == 'U' ? triu(A, 1) : tril(A, -1)
    return DisjointSum{eltype(A)}().(T, copy(transpose(strict)))
end
function materialize(H::Hermitian{<:Any,<:GPUSparseMatrix})
    A = parent(H)
    check_symmetric_eltype(eltype(A))
    strict = H.uplo == 'U' ? triu(A, 1) : tril(A, -1)
    return DisjointSum{eltype(A)}().(strict, copy(adjoint(strict)), real.(band(A, 0, 0)))
end
# (adding Bools gives an Int)
struct DisjointSum{T} end
@inline (::DisjointSum{T})(xs...) where {T} = convert(T, +(xs...))

Base.:(*)(A::GPUSparseMatrixOperand, B::GPUSparseMatrixOperand) =
    sparse_product(materialize(A), materialize(B))

function sparse_product(A::GPUSparseMatrix, B::GPUSparseMatrix)
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("A has dimensions $(size(A)), B has dimensions $(size(B))"))
    if nnz(A) == 0 || nnz(B) == 0
        T = Base.promote_op(LinearAlgebra.matprod, eltype(A), eltype(B))
        return empty_sparse(matrix_format(A), nonzeros(A), T, promote_type(indtype(A), indtype(B)),
                            (size(A, 1), size(B, 2)),
                            promote_type(pointer_type(A), pointer_type(B)))
    end
    return sparse_gemm(canonicalize(A), canonicalize(B))
end

# With a sparse destination, `C` gets the union of the structures of both terms, where a term
# with a zero factor does not contribute any. This resizes the buffers of `C`.
function LinearAlgebra.mul!(C::GPUSparseMatrix, tA::AbstractChar, tB::AbstractChar,
                            A::GPUSparseMatrix, B::GPUSparseMatrix, α::Number, β::Number)
    check_product(C, tA, tB, A, B)
    iszero(α) && return copyto!(C, iszero(β) ? zero(C) : β .* C)
    P = sparse_product(materialize(LinearAlgebra.wrap(A, tA)),
                       materialize(LinearAlgebra.wrap(B, tB)))
    R = iszero(β) ? α .* P : α .* P .+ β .* C
    return copyto!(C, convert(matrix_format(C), R))
end
# with a dense one, it is not
function LinearAlgebra.mul!(C::AnyGPUMatrix, tA::AbstractChar, tB::AbstractChar,
                            A::GPUSparseMatrix, B::GPUSparseMatrix, α::Number, β::Number)
    check_product(C, tA, tB, A, B)
    is_empty_product(α, A, B) && return scale!(C, β)
    P = sparse_product(materialize(LinearAlgebra.wrap(A, tA)),
                       materialize(LinearAlgebra.wrap(B, tB)))
    if iszero(β)
        C .= α .* P
    else
        C .= α .* P .+ β .* C
    end
    return C
end


## triangular operations

const AnyGPUVecOrMat = Union{AnyGPUVector,AnyGPUMatrix}

# a dense array that `X` can be copied from or to
solve_operand(X::AbstractGPUArray) = X
solve_operand(X) = similar(X, eltype(X), size(X))

function LinearAlgebra.generic_trimatdiv!(C::AnyGPUVecOrMat, uploc, isunitc, tfun::Function,
                                          A::AbstractGPUSparseMatrix, B::AnyGPUVecOrMat)
    n = LinearAlgebra.checksquare(A)
    n == size(B, 1) ||
        throw(DimensionMismatch("A has dimensions $(size(A)), B has dimensions $(size(B))"))
    size(C) == size(B) ||
        throw(DimensionMismatch("C has dimensions $(size(C)), needs $(size(B))"))
    isempty(C) && return C
    if nnz(A) == 0
        # `op(A)` is the identity with a unit diagonal, and has none otherwise. The first
        # missing entry is where the substitution starts, as in SparseArrays.
        isunitc == 'U' || throw(SingularException((uploc == 'U') == (tfun === identity) ? n : 1))
        return C === B ? C : copyto!(C, B)
    end
    # hooks only get plain arrays
    Y = solve_operand(C)
    X = B === C ? Y : solve_operand(B)
    X === B || copyto!(X, B)
    solve! = C isa AbstractVector ? sparse_sv! : sparse_sm!
    solve!(Char(uploc), trans_char(tfun), Char(isunitc), A, X, Y)
    Y === C || copyto!(C, Y)
    return C
end
# (some versions of LinearAlgebra choose the triangle to solve with from the values)
LinearAlgebra.ldiv!(A::LinearAlgebra.UpperOrLowerTriangular{<:Any,<:SparseOperand{AbstractGPUSparseMatrix}},
                    B::AnyGPUVecOrMat) = ldiv!(B, A, B)

LinearAlgebra.generic_trimatmul!(C::AnyGPUVecOrMat, uploc, isunitc, tfun::Function,
                                 A::GPUSparseMatrix, B::AnyGPUVecOrMat) =
    mul!(C, tfun(materialize(wrap_triangular(A, uploc, isunitc))), C === B ? copy(B) : B)
wrap_triangular(A, uploc, isunitc) =
    uploc == 'U' ? (isunitc == 'U' ? UnitUpperTriangular(A) : UpperTriangular(A)) :
                   (isunitc == 'U' ? UnitLowerTriangular(A) : LowerTriangular(A))


## matrix exponential

"""
    exp(A::GPUSparseMatrix; threshold=1e-7, nonzero_tol=1e-14)

The matrix exponential of a square sparse matrix, by scaling and squaring a truncated
Taylor series, dropping entries below `nonzero_tol` as it goes. The series is truncated
when a term's largest magnitude falls below `threshold`.
"""
function LinearAlgebra.exp(A::GPUSparseMatrix; threshold=1e-7, nonzero_tol=1e-14)
    LinearAlgebra.checksquare(A)
    A = float(A)
    T = eltype(A)
    # scale A to norm at most 1 by a power of two
    scaling = max(one(real(T)), nextpow(2, max(norm(A, Inf), floatmin(real(T)))))
    A = A ./ T(scaling)
    P = sparse_identity(A, one(T))
    term = P
    k = 1
    while true
        term = (T(1 / k) * A) * term
        droptol!(term, nonzero_tol)
        P = P + term
        norm(term, Inf) > threshold || break
        k += 1
    end
    for _ in 1:Int(log2(scaling))
        P = P * P
        if nnz(P) / length(P) < 0.25
            droptol!(P, nonzero_tol)
        end
    end
    return P
end
