# assembly of sparse arrays from coordinates

@kernel function unpack_key_kernel(major, minor, keys, nminor)
    k = @index(Global, Linear)
    if k <= length(keys)
        key = @inbounds keys[k] - 1
        @inbounds major[k] = (key ÷ nminor + 1) % eltype(major)
        @inbounds minor[k] = (key % nminor + 1) % eltype(minor)
    end
end

function check_coordinates(I::AbstractVector, m::Integer, name)
    isempty(I) || all(i -> 1 <= i <= m, I) ||
        throw(ArgumentError("all $name indices must be in 1:$m"))
    return
end

"""
    GPUArrays.generic_assemble(I, J, V, m, n, combine, [Ti]; major=:col)

Assemble the entries `V[k]` at coordinates `(I[k], J[k])` of an `m`×`n` sparse matrix on
the device, combining the values of repeated coordinates with `combine`, from left to
right in input order (as `sparse(I, J, V, m, n, combine)` does). Returns the sorted, unique
major and minor indices of the entries (rows and columns for `major=:row`, columns and
rows for `major=:col`), with element type `Ti`, and their values, from which any format can be
built.

The coordinates are sorted on packed `Int64` keys with a stable sort, which keeps repeated
coordinates in input order. `combine` must be associative.
"""
function generic_assemble(I::AbstractVector, J::AbstractVector, V::AbstractVector,
                          m::Integer, n::Integer, combine,
                          ::Type{Ti}=promote_type(eltype(I), eltype(J));
                          major::Symbol=:col) where {Ti}
    length(I) == length(J) == length(V) ||
        throw(ArgumentError("the coordinate and value vectors must have the same length"))
    check_coordinates(I, m, "row")
    check_coordinates(J, n, "column")
    m, n = Int(m), Int(n)
    check_sparse_dims(Ti, (m, n))
    majors, minors, dims = major === :col ? (J, I, (n, m)) :
                           major === :row ? (I, J, (m, n)) :
                           throw(ArgumentError("major must be :row or :col"))

    keys = packed_keys(majors, minors, dims)
    sorted_vals = copyto!(similar(V), V)
    AK.sort_by_key!(keys, sorted_vals)
    unique_keys, vals = reduce_by_key(combine, keys, sorted_vals)
    free_buffer!(keys)
    free_buffer!(sorted_vals)

    out_major = similar(I, Ti, length(unique_keys))
    out_minor = similar(I, Ti, length(unique_keys))
    unpack_key_kernel(get_backend(unique_keys))(out_major, out_minor, unique_keys,
                                                Int64(dims[2]); ndrange=length(unique_keys))
    free_buffer!(unique_keys)
    return out_major, out_minor, vals
end

default_combine(::Type{Bool}) = |
default_combine(::Type) = +

const AnyGPUIndices = AnyGPUVector{<:Integer}

# `combine` can be any callable, with separate methods for functions to be more specific
# than SparseArrays' own
function assemble_matrix(I, J, V, m::Integer, n::Integer, combine, ::Type{S}, ::Type{Ti},
                         ::Type{Tp}=Ti) where {S,Ti,Tp}
    m, n = Int(m), Int(n)
    major, minor, vals = generic_assemble(I, J, V, m, n, combine, Ti;
                                          major=S <: GPUSparseMatrixCSC ? :col : :row)
    if S <: GPUSparseMatrixCSC
        GPUSparseMatrixCSC(compress(major, n, Tp), minor, vals, (m, n))
    elseif S <: GPUSparseMatrixCSR
        GPUSparseMatrixCSR(compress(major, m, Tp), minor, vals, (m, n))
    else
        GPUSparseMatrixCOO(major, minor, vals, (m, n))
    end
end
assembly_indtype(I, J, V, m, n) =
    sparse_indtype(V, promote_type(eltype(I), eltype(J)), max(Int(m), Int(n), length(V) + 1))
for C in (:Function, :Any)
    @eval begin
        SparseArrays.sparse(I::AnyGPUIndices, J::AnyGPUIndices, V::AnyGPUVector, m::Integer,
                            n::Integer, combine::$C; fmt::Symbol=:csc) =
            assemble_matrix(I, J, V, m, n, combine, sparse_format(fmt),
                            assembly_indtype(I, J, V, m, n))
        SparseArrays.sparse(I::AnyGPUIndices, J::AnyGPUIndices, v::Number, m::Integer,
                            n::Integer, combine::$C; fmt::Symbol=:csc) =
            sparse(I, J, fill!(similar(I, typeof(v)), v), m, n, combine; fmt)
    end
end

"""
    sparse(I, J, V, [m, n, combine]; fmt=:csc)
    sparse(I, J, V, [m, n]; fmt=:csc, combine)

Assemble a GPU sparse matrix from GPU vectors of coordinates `I`, `J` and values `V` (or a
single value), like `SparseArrays.sparse`: repeated coordinates are combined with
`combine` (by default `+`, or `|` for `Bool` values) in input order, and explicit zeros are
kept. `fmt` selects the format: `:csc`, `:csr` or `:coo`.
"""
SparseArrays.sparse(::AnyGPUIndices, ::AnyGPUIndices, ::AnyGPUVector, ::Integer, ::Integer, ::Any)

# the defaults: `+`, or `|` for Bool values, and the dimensions that hold the coordinates.
# (Separate methods for Bool values keep these more specific than SparseArrays' own.)
for V in (:AnyGPUVector, :(AnyGPUVector{Bool}), :Number, :Bool)
    @eval begin
        SparseArrays.sparse(I::AnyGPUIndices, J::AnyGPUIndices, V::$V, m::Integer, n::Integer;
                            fmt::Symbol=:csc, combine=default_combine(eltype(V))) =
            sparse(I, J, V, m, n, combine; fmt)
        SparseArrays.sparse(I::AnyGPUIndices, J::AnyGPUIndices, V::$V; kwargs...) =
            sparse(I, J, V, sparse_extent(I), sparse_extent(J); kwargs...)
    end
end

# the smallest dimension that holds the given indices
sparse_extent(I::AbstractVector) = isempty(I) ? 0 : Int(maximum(I))

function assemble_vector(I, V, n::Integer, combine)
    n = Int(n)
    J = fill!(similar(I), one(eltype(I)))
    Ti = sparse_indtype(V, eltype(I), max(n, length(V) + 1))
    nzInd, _, vals = generic_assemble(I, J, V, n, 1, combine, Ti; major=:row)
    GPUSparseVector(nzInd, vals, n)
end
for C in (:Function, :Any)
    @eval begin
        SparseArrays.sparsevec(I::AnyGPUIndices, V::AnyGPUVector, n::Integer, combine::$C) =
            assemble_vector(I, V, n, combine)
        SparseArrays.sparsevec(I::AnyGPUIndices, v::Number, n::Integer, combine::$C) =
            assemble_vector(I, fill!(similar(I, typeof(v)), v), n, combine)
        SparseArrays.sparsevec(I::AnyGPUIndices, V::Union{AnyGPUVector,Number}, combine::$C) =
            sparsevec(I, V, sparse_extent(I), combine)
    end
end
"""
    sparsevec(I, V, [n, combine])

Assemble a GPU sparse vector from GPU vectors of indices `I` and values `V` (or a single
value), like `SparseArrays.sparsevec`.
"""
SparseArrays.sparsevec(::AnyGPUIndices, ::AnyGPUVector, ::Integer, ::Any)

for V in (:AnyGPUVector, :(AnyGPUVector{Bool}), :Number, :Bool)
    @eval begin
        SparseArrays.sparsevec(I::AnyGPUIndices, V::$V, n::Integer) =
            sparsevec(I, V, n, default_combine(eltype(V)))
        SparseArrays.sparsevec(I::AnyGPUIndices, V::$V) = sparsevec(I, V, sparse_extent(I))
    end
end

const GPUDiagonal = Pair{<:Integer,<:AnyGPUVector}

"""
    spdiagm(kv::Pair{<:Integer,<:AbstractGPUVector}...)
    spdiagm(m, n, kv...)

A GPU sparse matrix in CSC format with the vectors `kv[i].second` on the diagonals
`kv[i].first`, like `SparseArrays.spdiagm`. Values on the same diagonal are added.
"""
SparseArrays.spdiagm(kv::GPUDiagonal, kvs::GPUDiagonal...) = spdiagm_gpu(nothing, kv, kvs...)
SparseArrays.spdiagm(m::Integer, n::Integer, kv::GPUDiagonal, kvs::GPUDiagonal...) =
    spdiagm_gpu((Int(m), Int(n)), kv, kvs...)
SparseArrays.spdiagm(v::AnyGPUVector) = spdiagm(0 => v)
SparseArrays.spdiagm(m::Integer, n::Integer, v::AnyGPUVector) = spdiagm(m, n, 0 => v)

@kernel function diagonal_coordinates_kernel(I, J, k)
    i = @index(Global, Linear)
    if i <= length(I)
        @inbounds I[i] = k >= 0 ? i : i - k
        @inbounds J[i] = k >= 0 ? i + k : i
    end
end

function spdiagm_gpu(dims, kv::Pair{<:Integer,<:AnyGPUVector}...)
    # the extent that holds every diagonal, as in SparseArrays
    m, n = if dims === nothing
        extent = maximum(((k, v),) -> length(v) + abs(k), kv)
        (extent, extent)
    else
        dims
    end
    for (k, v) in kv
        rows, cols = length(v) + max(0, -k), length(v) + max(0, k)
        (rows <= m && cols <= n) ||
            throw(DimensionMismatch("diagonal $k of length $(length(v)) does not fit in a $m×$n matrix"))
    end
    length(kv) == 1 && return single_diagonal(m, n, only(kv)...)

    Tv = mapreduce(((_, v),) -> eltype(v), promote_type, kv)
    proto = last(first(kv))
    total = sum(((_, v),) -> length(v), kv)
    I = similar(proto, Int, total)
    J = similar(proto, Int, total)
    V = similar(proto, Tv, total)
    offset = 0
    for (k, v) in kv
        len = length(v)
        range = offset+1:offset+len
        diagonal_coordinates_kernel(get_backend(proto))(view(I, range), view(J, range), k;
                                                        ndrange=len)
        view(V, range) .= v
        offset += len
    end
    return sparse(I, J, V, m, n, default_combine(Tv))
end

# a single diagonal, whose entries need no sorting
function single_diagonal(m, n, k, v)
    len = length(v)
    vals = copy(v)
    Ti = sparse_indtype(vals, Int, max(m, n, len + 1))
    colPtr = similar(vals, Ti, n + 1)
    colPtr .= (clamp.(Base.OneTo(n + 1) .- 1 .- max(0, k), 0, len) .+ 1) .% Ti
    rowVal = similar(vals, Ti, len)
    rowVal .= (Base.OneTo(len) .+ max(0, -k)) .% Ti
    return GPUSparseMatrixCSC(colPtr, rowVal, vals, (m, n))
end
