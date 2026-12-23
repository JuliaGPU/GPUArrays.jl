# reductions

# `op` folded over `n ≥ 1` copies of `x`, as the implicit zeros of a sparse array contribute
# to a reduction: by repeated squaring for an associative `op` (e.g. `n * x` for `+`), and a
# single `x` for idempotent ones.
@inline function _fold_repeated(op, x, n::Integer)
    _isidempotent(op) && return x
    result = x
    power = x
    n -= one(n)
    while n > 0
        if isodd(n)
            result = op(result, power)
        end
        power = op(power, power)
        n >>= 1
    end
    return result
end
_isidempotent(op) = false
_isidempotent(::Union{typeof(max), typeof(min), typeof(|), typeof(&)}) = true

# reduce the stored values `nzVal[first_ptr:last_ptr]` of a slice that also contains
# `nzeros` implicit zeros, and has at least one element. As in SparseArrays, the stored
# values are reduced first and the implicit zeros folded in afterwards, so `op` is assumed
# to be commutative as well as associative.
@inline function _reduce_slice(f, op, ::Type{T}, nzVal, first_ptr, last_ptr, nzeros) where {T}
    if first_ptr <= last_ptr
        val = convert(T, f(@inbounds nzVal[first_ptr]))
        for ptr in first_ptr+one(first_ptr):last_ptr
            val = convert(T, op(val, f(@inbounds nzVal[ptr])))
        end
        if nzeros > 0
            val = convert(T, op(val, _fold_repeated(op, convert(T, f(zero(eltype(nzVal)))), nzeros)))
        end
        val
    else
        _fold_repeated(op, convert(T, f(zero(eltype(nzVal)))), nzeros)
    end
end

# every thread reduces one slice (a row of a CSR matrix, a column of a CSC one), which has
# `n` elements
@kernel function compressed_reduce_kernel(f::F, op::OP, output::AbstractArray{T}, ptr, nzVal,
                                          n) where {F, OP, T}
    j = @index(Global, Linear)
    if j ≤ length(output)
        # (in `Int`, as unsigned pointers would wrap for empty slices)
        first_ptr = @inbounds ptr[j] % Int
        last_ptr = @inbounds(ptr[j+1] % Int) - 1
        nzeros = n - (last_ptr - first_ptr + 1)
        @inbounds output[j] = _reduce_slice(f, op, T, nzVal, first_ptr, last_ptr, nzeros)
    end
end

# the element type of a reduction, relying on inference to reason through the map and
# reduce functions, or on the type of the initializer
function reduction_eltype(f, op, A, init)
    ET = Broadcast.combine_eltypes(f, (A,))
    ET = Base.promote_op(op, ET, ET)
    if init !== nothing
        ET = Base.promote_op(op, typeof(init), ET)
    end
    (ET === Union{} || ET === Any) &&
        error("mapreduce cannot figure the output element type, please pass an explicit init value")
    return ET
end

# every slice reduction `r` becomes `op(init, r)`; empty slices give `init`, or the
# reduction of an empty collection as in Base
empty_reduction(f, op, ::Type{Tv}, init) where {Tv} =
    init === nothing ? Base.mapreduce_empty(f, op, Tv) : init

# reduce the stored values, then fold in the implicit zeros
function reduce_all(f, op, A::GPUSparseArray, init)
    Tv = eltype(A)
    length(A) == 0 && return empty_reduction(f, op, Tv, init)
    ET = reduction_eltype(f, op, A, init)
    nzeros = length(A) - nnz(A)
    zeros = nzeros > 0 ? _fold_repeated(op, convert(ET, f(zero(Tv))), nzeros) : nothing
    if nnz(A) > 0
        stored = init === nothing ? mapreduce(f, op, nonzeros(A)) :
                                    mapreduce(f, op, nonzeros(A); init)
        return zeros === nothing ? stored : op(stored, zeros)
    else
        return init === nothing ? zeros : op(init, zeros)
    end
end

function Base.mapreduce(f, op, x::GPUSparseVector; dims=:, init=nothing)
    dims === Colon() && return reduce_all(f, op, x, init)
    dims == 1 || error("only dims=: or dims=1 is supported for sparse vectors")
    r = reduce_all(f, op, x, init)
    return fill!(similar(x.nzVal, typeof(r), 1), r)
end

function Base.mapreduce(f, op, A::GPUSparseMatrix; dims=:, init=nothing)
    dims === Colon() && return reduce_all(f, op, A, init)
    dims in (1, 2) || error("only dims=:, dims=1 or dims=2 is supported")

    # reduce along the compressed dimension, regrouping the entries if necessary. an atomic
    # scatter could reduce along the other dimension directly, for `+` and friends.
    B = convert(dims == 1 ? GPUSparseMatrixCSC : GPUSparseMatrixCSR, A)
    ET = reduction_eltype(f, op, A, init)
    output = similar(nonzeros(B), ET, dims == 1 ? (1, size(B, 2)) : (size(B, 1), 1))
    isempty(output) && return output
    if size(B, dims) == 0
        return fill!(output, empty_reduction(f, op, eltype(A), init))
    end
    compressed_reduce_kernel(get_backend(B))(f, op, output, compressed_ptr(B), nonzeros(B),
                                             minor_dim(B); ndrange=length(output))
    if init !== nothing
        output .= op.(init, output)
    end
    return output
end

# `nnz(A) == 0` means nothing is stored, otherwise check the stored values
Base.iszero(A::GPUSparseArray) = nnz(A) == 0 || all(iszero, nonzeros(A))

# The norm of the stored values, as in SparseArrays (and using the dense implementation,
# which scales to avoid overflow). Unlike SparseArrays, an implicit zero does count towards
# norms of negative order, which are no larger than the smallest magnitude.
function LinearAlgebra.norm(A::GPUSparseArray, p::Real=2)
    r = norm(nonzeros(A), p)
    return p < 0 && nnz(A) < length(A) ? min(r, zero(r)) : r
end

function LinearAlgebra.opnorm(A::GPUSparseMatrix, p::Real=2)
    T = float(real(eltype(A)))
    if p == Inf
        return isempty(A) ? zero(T) : T(maximum(sum(abs, A; dims=2)))
    elseif p == 1
        return isempty(A) ? zero(T) : T(maximum(sum(abs, A; dims=1)))
    else
        throw(ArgumentError("p=$p is not supported"))
    end
end

# `f` of the stored values, and of the implicit zeros if there are any
function Base.count(f, A::GPUSparseArray)
    n = nnz(A) == 0 ? 0 : count(f, nonzeros(A))
    return nnz(A) < length(A) && f(zero(eltype(A))) ? n + length(A) - nnz(A) : n
end
# (separate methods for functions, to be more specific than Base's)
for F in (:Function, :Any)
    @eval begin
        Base.any(f::$F, A::GPUSparseArray) =
            (nnz(A) > 0 && any(f, nonzeros(A))) || (nnz(A) < length(A) && f(zero(eltype(A))))
        Base.all(f::$F, A::GPUSparseArray) =
            (nnz(A) == 0 || all(f, nonzeros(A))) && (nnz(A) == length(A) || f(zero(eltype(A))))
    end
end
Base.any(A::GPUSparseArray) = any(identity, A)
Base.all(A::GPUSparseArray) = all(identity, A)


## dot products

function LinearAlgebra.dot(x::GPUSparseVector, y::GPUSparseVector)
    length(x) == length(y) ||
        throw(DimensionMismatch("x has length $(length(x)), y has length $(length(y))"))
    return sparse_dot(x, y)
end
function LinearAlgebra.dot(A::GPUSparseMatrix, B::GPUSparseMatrix)
    size(A) == size(B) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    return sparse_dot(A, B)
end
function sparse_dot(x, y)
    # `+` rather than `sum`, which would widen small integers
    eltype(x) <: Number && eltype(y) <: Number && return reduce(+, conj.(x) .* y)
    return reduce(+, dot.(x, y))
end
function LinearAlgebra.dot(x::GPUSparseVector, y::AnyGPUVector)
    length(x) == length(y) ||
        throw(DimensionMismatch("x has length $(length(x)), y has length $(length(y))"))
    T = typeof(dot(zero(eltype(x)), zero(eltype(y))))
    nnz(x) == 0 && return zero(T)
    return mapreduce((a, b) -> dot(a, b), +, x.nzVal, y[x.nzInd])
end
LinearAlgebra.dot(y::AnyGPUVector, x::GPUSparseVector) = conj(dot(x, y))
function LinearAlgebra.dot(x::AnyGPUVector, A::GPUSparseMatrix, y::AnyGPUVector)
    (length(x), length(y)) == size(A) ||
        throw(DimensionMismatch("x has length $(length(x)), A has size $(size(A)), y has length $(length(y))"))
    return dot(x, A * y)
end
