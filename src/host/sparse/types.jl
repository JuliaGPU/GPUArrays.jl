# GPU sparse array types

using SparseArrays: indtype, getcolptr, nonzeroinds

"""
    AbstractGPUSparseArray{Tv,Ti,N}

Supertype of the sparse arrays whose storage lives on a GPU. GPUArrays provides the formats
[`GPUSparseVector`](@ref), [`GPUSparseMatrixCSR`](@ref), [`GPUSparseMatrixCSC`](@ref) and
[`GPUSparseMatrixCOO`](@ref); back-ends only subtype this directly for formats that
GPUArrays does not implement (e.g. block-sparse formats of a vendor library).
"""
abstract type AbstractGPUSparseArray{Tv,Ti,N} <: AbstractSparseArray{Tv,Ti,N} end
const AbstractGPUSparseVector{Tv,Ti} = AbstractGPUSparseArray{Tv,Ti,1}
const AbstractGPUSparseMatrix{Tv,Ti} = AbstractGPUSparseArray{Tv,Ti,2}
const AbstractGPUSparseVecOrMat = Union{AbstractGPUSparseVector,AbstractGPUSparseMatrix}

# the checks below only look at host metadata; structural invariants (sorted, unique and
# in-bounds indices, consistent pointers) are the caller's responsibility, as for
# SparseArrays' raw constructors. `check_structure` verifies them on the device.
function check_sparse_dims(::Type{Ti}, dims::Dims) where {Ti}
    all(>=(0), dims) ||
        throw(ArgumentError("dimensions must be non-negative, got $dims"))
    all(d -> d <= typemax(Ti), dims) ||
        throw(ArgumentError("dimensions $dims do not fit index type $Ti"))
    return
end
# (`T` is the type of the pointers, or that of the indices for formats without any)
function check_sparse_nnz(::Type{T}, nnz::Integer) where {T}
    # pointers go up to nnz+1
    nnz < typemax(T) ||
        throw(ArgumentError("$nnz stored entries are too many to count with type $T"))
    return
end
function check_sparse_entries(::Type{T}, inds::AbstractVector, nzVal::AbstractVector) where {T}
    length(inds) == length(nzVal) ||
        throw(ArgumentError("index and value buffers must have the same length, got $(length(inds)) and $(length(nzVal))"))
    check_sparse_nnz(T, length(nzVal))
end
function check_sparse_ptr(ptr::AbstractVector, n::Integer)
    length(ptr) == n + 1 ||
        throw(ArgumentError("the pointer buffer must have length $(n + 1), got $(length(ptr))"))
    return
end

"""
    GPUArrays.sparse_indtype(::Type{Vv}, ::Type{Ti}, n)

The index type of a new sparse array with values in a `Vv`, for functions that are not given
one: `sparse` and the constructors with a dense array, assembly from coordinates, and `spdiagm`.
`Ti` is the type that SparseArrays uses, which is the default, and `n` the largest value the
indices and pointers can have. Back-ends whose vendor library works best with 32-bit indices
return `Int32` if `n` fits.
"""
sparse_indtype(::Type, ::Type{Ti}, n) where {Ti} = Ti

# the same for values that are copied from the dense array `x`
sparse_indtype(x::AbstractArray, ::Type{Ti}, n) where {Ti} =
    sparse_indtype(typeof(similar(x, 0)), Ti, n)

"""
    GPUArrays.sparse_cache(::Type{Vv})
    GPUArrays.sparse_cache(A)

The cache of a sparse matrix. The first form creates a new one for a matrix with values in a
`Vv`, or returns `nothing`, the default. The second form returns the one that was created for the
sparse array `A`, or `nothing`. The field that stores it is private.

The cache is for back-ends whose vendor library has state to reuse between operations on the
same matrix, such as a handle or an analysis of the sparsity pattern. These return a new,
mutable object from a method of the first form for their vector type:

```julia
GPUArrays.sparse_cache(::Type{<:ROCVector}) = AnalysisCache()
```

Every matrix gets a cache of its own when it is constructed: copies, conversions and
transposes start with an empty one, and matrices in kernels have none, as `sparse_cache` is
called for the device-side vector type. GPUArrays calls [`GPUArrays.reset_sparse_cache!`](@ref)
before it changes the pattern of a matrix, but not when only the values change, so a cache can
only hold what follows from the pattern. Allocate the buffers it keeps in
[`GPUArrays.@uncached`](@ref): the first use of a matrix may be in a user's
[`GPUArrays.@cached`](@ref) block, which recycles the memory allocated there. The cache is
responsible for its own locking and for releasing the resources it holds.
"""
sparse_cache(::Type) = nothing

"""
    GPUArrays.reset_sparse_cache!(A)

Discard what a back-end keeps in the cache of the sparse matrix `A` (see
[`GPUArrays.sparse_cache`](@ref)). Operations that change the sparsity pattern of `A` do this
themselves. Call it after writing to the index buffers of `A` directly; changing the values in
`nonzeros(A)` does not need it.

Back-ends implement this function for the type of their cache.
"""
reset_sparse_cache!(::Nothing) = nothing

"""
    GPUSparseMatrixCSR(rowPtr, colVal, nzVal, dims)

A sparse matrix in compressed sparse row format, stored in the dense vectors `rowPtr`
(length `m+1`), `colVal` and `nzVal` (length `nnz`). The stored entries of row `i` are at
positions `rowPtr[i]:rowPtr[i+1]-1`, with their columns in `colVal` and their values in
`nzVal`. The columns in a row must be sorted and unique; explicitly stored zeros are
allowed. The constructor borrows the buffers rather than copying them.

The pointer, index and value buffers are typically GPU vectors, whose types `Vp`, `Vi` and `Vv`
are part of the matrix type (`GPUSparseMatrixCSR{Tv,Ti,Vp,Vi,Vv}`), so that generic code
allocates new buffers with `similar` on the existing ones. Back-ends provide aliases for their
storage, e.g. `const MtlSparseMatrixCSR{Tv,Ti} =
GPUSparseMatrixCSR{Tv,Ti,<:MtlVector{Ti},<:MtlVector{Ti},<:MtlVector{Tv}}`.

The pointers can be of another type than the indices `Ti`. A matrix with more stored entries
than an `Int32` can count needs `Int64` pointers, but can still have `Int32` indices if its
dimensions fit. GPUArrays only makes such a matrix from operands that have one already.

The same struct is used on the device: `adapt` converts the buffers, so kernels can read
the fields of a sparse matrix passed as an argument.
"""
struct GPUSparseMatrixCSR{Tv,Ti<:Integer,Vp<:AbstractVector{<:Integer},Vi<:AbstractVector{Ti},
                          Vv<:AbstractVector{Tv},C} <: AbstractGPUSparseMatrix{Tv,Ti}
    rowPtr::Vp
    colVal::Vi
    nzVal::Vv
    dims::Dims{2}
    cache::C

    function GPUSparseMatrixCSR{Tv,Ti,Vp,Vi,Vv}(rowPtr::Vp, colVal::Vi, nzVal::Vv,
                                               dims::NTuple{2,Integer}) where {Tv,Ti,Vp,Vi,Vv}
        dims = Dims{2}(dims)
        check_sparse_dims(Ti, dims)
        check_sparse_ptr(rowPtr, dims[1])
        check_sparse_entries(eltype(Vp), colVal, nzVal)
        cache = sparse_cache(Vv)
        new{Tv,Ti,Vp,Vi,Vv,typeof(cache)}(rowPtr, colVal, nzVal, dims, cache)
    end
end

"""
    GPUSparseMatrixCSC(colPtr, rowVal, nzVal, dims)

A sparse matrix in compressed sparse column format, the layout of `SparseMatrixCSC`: the
stored entries of column `j` are at positions `colPtr[j]:colPtr[j+1]-1`, with their rows
(sorted and unique) in `rowVal` and their values in `nzVal`. See
[`GPUSparseMatrixCSR`](@ref) for the storage type parameters.
"""
struct GPUSparseMatrixCSC{Tv,Ti<:Integer,Vp<:AbstractVector{<:Integer},Vi<:AbstractVector{Ti},
                          Vv<:AbstractVector{Tv},C} <: AbstractGPUSparseMatrix{Tv,Ti}
    colPtr::Vp
    rowVal::Vi
    nzVal::Vv
    dims::Dims{2}
    cache::C

    function GPUSparseMatrixCSC{Tv,Ti,Vp,Vi,Vv}(colPtr::Vp, rowVal::Vi, nzVal::Vv,
                                               dims::NTuple{2,Integer}) where {Tv,Ti,Vp,Vi,Vv}
        dims = Dims{2}(dims)
        check_sparse_dims(Ti, dims)
        check_sparse_ptr(colPtr, dims[2])
        check_sparse_entries(eltype(Vp), rowVal, nzVal)
        cache = sparse_cache(Vv)
        new{Tv,Ti,Vp,Vi,Vv,typeof(cache)}(colPtr, rowVal, nzVal, dims, cache)
    end
end

"""
    GPUSparseMatrixCOO(rowInd, colInd, nzVal, dims)

A sparse matrix in coordinate format: stored entry `k` is at `(rowInd[k], colInd[k])` and
has value `nzVal[k]`. The entries must be sorted in row-major order without duplicate
coordinates, which makes the format a CSR matrix with explicit row indices. Unordered
coordinates with duplicates are the input of `sparse(I, J, V, m, n, combine)` instead.
See [`GPUSparseMatrixCSR`](@ref) for the storage type parameters.
"""
struct GPUSparseMatrixCOO{Tv,Ti<:Integer,Vi<:AbstractVector{Ti},Vv<:AbstractVector{Tv},C} <:
       AbstractGPUSparseMatrix{Tv,Ti}
    rowInd::Vi
    colInd::Vi
    nzVal::Vv
    dims::Dims{2}
    cache::C

    function GPUSparseMatrixCOO{Tv,Ti,Vi,Vv}(rowInd::Vi, colInd::Vi, nzVal::Vv,
                                            dims::NTuple{2,Integer}) where {Tv,Ti,Vi,Vv}
        dims = Dims{2}(dims)
        check_sparse_dims(Ti, dims)
        check_sparse_entries(Ti, rowInd, nzVal)
        check_sparse_entries(Ti, colInd, nzVal)
        cache = sparse_cache(Vv)
        new{Tv,Ti,Vi,Vv,typeof(cache)}(rowInd, colInd, nzVal, dims, cache)
    end
end

"""
    GPUSparseVector(nzInd, nzVal, len)

A sparse vector of length `len` with stored entries at the sorted, unique indices `nzInd`
and values `nzVal`, the layout of `SparseVector`. See [`GPUSparseMatrixCSR`](@ref) for the
storage type parameters.
"""
struct GPUSparseVector{Tv,Ti<:Integer,Vi<:AbstractVector{Ti},Vv<:AbstractVector{Tv}} <:
       AbstractGPUSparseVector{Tv,Ti}
    nzInd::Vi
    nzVal::Vv
    len::Int

    function GPUSparseVector{Tv,Ti,Vi,Vv}(nzInd::Vi, nzVal::Vv, len::Integer) where {Tv,Ti,Vi,Vv}
        check_sparse_dims(Ti, (Int(len),))
        check_sparse_entries(Ti, nzInd, nzVal)
        new{Tv,Ti,Vi,Vv}(nzInd, nzVal, len)
    end
end

for (S, args) in ((:GPUSparseMatrixCSR, (:rowPtr, :colVal)),
                  (:GPUSparseMatrixCSC, (:colPtr, :rowVal)))
    @eval $S($(args[1])::Vp, $(args[2])::Vi, nzVal::Vv, dims::NTuple{2,Integer}) where
            {Vp<:AbstractVector{<:Integer},Ti<:Integer,Vi<:AbstractVector{Ti},Tv,Vv<:AbstractVector{Tv}} =
        $S{Tv,Ti,Vp,Vi,Vv}($(args[1]), $(args[2]), nzVal, dims)
end
GPUSparseMatrixCOO(rowInd::Vi, colInd::Vi, nzVal::Vv, dims::NTuple{2,Integer}) where
        {Ti<:Integer,Vi<:AbstractVector{Ti},Tv,Vv<:AbstractVector{Tv}} =
    GPUSparseMatrixCOO{Tv,Ti,Vi,Vv}(rowInd, colInd, nzVal, dims)
GPUSparseVector(nzInd::Vi, nzVal::Vv, len::Integer) where
        {Ti<:Integer,Vi<:AbstractVector{Ti},Tv,Vv<:AbstractVector{Tv}} =
    GPUSparseVector{Tv,Ti,Vi,Vv}(nzInd, nzVal, len)

const GPUSparseMatrixCompressed = Union{GPUSparseMatrixCSR,GPUSparseMatrixCSC}
const GPUSparseMatrix = Union{GPUSparseMatrixCSR,GPUSparseMatrixCSC,GPUSparseMatrixCOO}
const GPUSparseArray = Union{GPUSparseVector,GPUSparseMatrix}

# the abstract types of GPUArrays 12 remain available for dispatch, but the formats are
# concrete now, so they cannot be subtyped anymore
Base.@deprecate_binding AbstractGPUSparseMatrixCSR GPUSparseMatrixCSR false
Base.@deprecate_binding AbstractGPUSparseMatrixCSC GPUSparseMatrixCSC false
Base.@deprecate_binding AbstractGPUSparseMatrixCOO GPUSparseMatrixCOO false


## accessors

Base.size(A::GPUSparseMatrix) = A.dims
Base.size(x::GPUSparseVector) = (x.len,)

SparseArrays.nnz(A::GPUSparseArray) = length(A.nzVal)
SparseArrays.nonzeros(A::GPUSparseArray) = A.nzVal

SparseArrays.getcolptr(A::GPUSparseMatrixCSC) = A.colPtr
SparseArrays.rowvals(A::GPUSparseMatrixCSC) = A.rowVal
SparseArrays.nzrange(A::GPUSparseMatrixCSC, col::Integer) =
    @inbounds A.colPtr[col]:(A.colPtr[col+1] - one(eltype(A.colPtr)))

# a view of a column of a CSC matrix exposes its stored entries, as in SparseArrays, which
# also works in kernels
const GPUSparseColumnView = SubArray{<:Any,1,<:GPUSparseMatrixCSC,<:Tuple{Base.Slice,Integer}}
SparseArrays.nzrange(v::GPUSparseColumnView) = nzrange(parent(v), last(parentindices(v)))
SparseArrays.nnz(v::GPUSparseColumnView) = length(nzrange(v))
SparseArrays.nonzeros(v::GPUSparseColumnView) = view(nonzeros(parent(v)), nzrange(v))
SparseArrays.rowvals(v::GPUSparseColumnView) = view(rowvals(parent(v)), nzrange(v))
SparseArrays.nonzeroinds(v::GPUSparseColumnView) = rowvals(v)

SparseArrays.nonzeroinds(x::GPUSparseVector) = x.nzInd
SparseArrays.rowvals(x::GPUSparseVector) = x.nzInd

KernelAbstractions.get_backend(A::GPUSparseArray) = get_backend(A.nzVal)

# What the lazy transpose and adjoint of a matrix, 'T' and 'C', do to its elements. Those can be
# blocks, such as an SMatrix. The layout of a transpose has the elements of the matrix itself, so
# this has to be applied to them wherever one is read as the other.
value_op(t::AbstractChar, ::Type{<:Number}) = t == 'C' ? conj : identity
value_op(t::AbstractChar, ::Type) = t == 'C' ? adjoint : t == 'T' ? transpose : identity

# the pointer and index buffers of a compressed matrix, whatever its orientation
compressed_ptr(A::GPUSparseMatrixCSR) = A.rowPtr
compressed_ptr(A::GPUSparseMatrixCSC) = A.colPtr
compressed_ind(A::GPUSparseMatrixCSR) = A.colVal
compressed_ind(A::GPUSparseMatrixCSC) = A.rowVal

# The type that counts the stored entries of `A`: that of its pointers, or that of its indices
# if the format has no pointers. Results get the promoted type of their operands.
pointer_type(::GPUSparseMatrixCSR{<:Any,<:Any,Vp}) where {Vp} = eltype(Vp)
pointer_type(::GPUSparseMatrixCSC{<:Any,<:Any,Vp}) where {Vp} = eltype(Vp)
pointer_type(A::Union{GPUSparseMatrixCOO,GPUSparseVector}) = indtype(A)

# the size of the dimension the pointers compress, and of the other one
major_dim(A::GPUSparseMatrixCSR) = size(A, 1)
major_dim(A::GPUSparseMatrixCSC) = size(A, 2)
minor_dim(A::GPUSparseMatrixCSR) = size(A, 2)
minor_dim(A::GPUSparseMatrixCSC) = size(A, 1)

# the buffers of a sparse array, in the order of its fields
sparse_buffers(A::GPUSparseMatrixCSR) = (A.rowPtr, A.colVal, A.nzVal)
sparse_buffers(A::GPUSparseMatrixCSC) = (A.colPtr, A.rowVal, A.nzVal)
sparse_buffers(A::GPUSparseMatrixCOO) = (A.rowInd, A.colInd, A.nzVal)
sparse_buffers(A::GPUSparseVector) = (A.nzInd, A.nzVal)
# the host arrays with the same layout, to copy from and to them
sparse_buffers(A::SparseMatrixCSC) = (getcolptr(A), rowvals(A), nonzeros(A))
sparse_buffers(x::SparseVector) = (nonzeroinds(x), nonzeros(x))

sparse_cache(A::GPUSparseMatrix) = getfield(A, :cache)
sparse_cache(::GPUSparseVector) = nothing
reset_sparse_cache!(A::GPUSparseMatrix) = (reset_sparse_cache!(sparse_cache(A)); A)
reset_sparse_cache!(x::GPUSparseVector) = x

function unsafe_free!(A::GPUSparseArray)
    reset_sparse_cache!(A)
    foreach(unsafe_free!, sparse_buffers(A))
    return
end

# The matrix types of most back-ends used to be mutable. Assigning to one of the buffers copies
# into it instead.
function Base.setproperty!(A::GPUSparseArray, name::Symbol, x)
    buf = getfield(A, name)
    buf isa AbstractVector && length(buf) == length(x) ||
        throw(ArgumentError("cannot change the size of a sparse array or its number of entries by assigning to `$name`, construct a new array instead"))
    Base.depwarn("Assigning to the fields of a sparse array is deprecated, use `nonzeros(A) .= x` or construct a new array.", :setproperty!)
    name === :nzVal || reset_sparse_cache!(A)
    copyto!(buf, x)
    return x
end

# two sparse arrays alias when any of their buffers do
Base.dataids(A::GPUSparseArray) = mapreduce(Base.dataids, (a, b) -> (a..., b...), sparse_buffers(A))
Base.unaliascopy(A::GPUSparseArray) = copy(A)


## allocation

# a copy of `src` converted to eltype `T`
function convert_buffer(::Type{T}, src::AbstractVector) where {T}
    dst = similar(src, T)
    dst .= src
    return dst
end

# the same for indices, which are converted without checks because the callers have
# verified that the dimensions and the number of entries fit the new type
function convert_index_buffer(::Type{T}, src::AbstractVector) where {T<:Integer}
    T == eltype(src) && return copy(src)
    dst = similar(src, T)
    dst .= src .% T
    return dst
end

# copies of all index buffers of `A`, with indices of type `Ti` and pointers of type `Tp`
function convert_index_buffers(A::GPUSparseArray, ::Type{Ti}, ::Type{Tp}) where {Ti,Tp}
    check_sparse_dims(Ti, size(A))
    check_sparse_nnz(Tp, nnz(A))
    ptr, rest... = Base.front(sparse_buffers(A))
    T = A isa GPUSparseMatrixCompressed ? Tp : Ti
    return (convert_index_buffer(T, ptr), map(x -> convert_index_buffer(Ti, x), rest)...)
end

# an empty compressed pointer buffer for `n` slices
empty_ptr(proto::AbstractVector, ::Type{Ti}, n::Integer) where {Ti} =
    fill!(similar(proto, Ti, n + 1), one(Ti))

# SparseArrays semantics: `similar(A[, Tv[, Ti]])` copies the structure and leaves the
# values uninitialized, while `similar(A, Tv, dims)` returns an array without stored
# entries (even when `dims == size(A)`): a sparse matrix of the same format for two
# dimensions, a sparse vector for one, and a dense array for more. The pointers keep their
# type, unless an index type is given, which then applies to them too.
Base.similar(A::GPUSparseArray) = similar(A, eltype(A))
Base.similar(A::GPUSparseArray, ::Type{Tv}) where {Tv} =
    similar_structure(A, Tv, indtype(A), pointer_type(A))
Base.similar(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    similar_structure(A, Tv, Ti, Ti)
similar_structure(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, ::Type{Tp}) where {Tv,Ti,Tp} =
    sparse_format_type(A)(convert_index_buffers(A, Ti, Tp)..., similar(A.nzVal, Tv),
                          A isa GPUSparseVector ? length(A) : size(A))

Base.similar(A::GPUSparseArray, dims::Dims) = similar(A, eltype(A), dims)
Base.similar(A::GPUSparseArray, ::Type{Tv}, dims::Dims) where {Tv} =
    similar(A, Tv, indtype(A), dims)
Base.similar(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, dims::Dims) where {Tv,Ti} =
    similar(A.nzVal, Tv, dims)
Base.similar(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, m::Integer, n::Integer...) where {Tv,Ti} =
    similar(A, Tv, Ti, Dims((m, n...)))
function Base.similar(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, dims::Dims{1}) where {Tv,Ti}
    GPUSparseVector(similar(A.nzVal, Ti, 0), similar(A.nzVal, Tv, 0), dims[1])
end
function Base.similar(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, dims::Dims{2}) where {Tv,Ti}
    empty_sparse(matrix_format(A), A.nzVal, Tv, Ti, dims)
end

# the matrix format that allocations derived from `A` use; vectors become CSC, as
# `similar(::SparseVector, T, (m, n))` does in SparseArrays
matrix_format(::GPUSparseMatrixCSR) = GPUSparseMatrixCSR
matrix_format(::GPUSparseMatrixCSC) = GPUSparseMatrixCSC
matrix_format(::GPUSparseMatrixCOO) = GPUSparseMatrixCOO
matrix_format(::GPUSparseVector) = GPUSparseMatrixCSC

# the same as a value of the `fmt` keyword (see `sparse_format`)
matrix_format_symbol(::GPUSparseMatrixCSR) = :csr
matrix_format_symbol(::GPUSparseMatrixCSC) = :csc
matrix_format_symbol(::GPUSparseMatrixCOO) = :coo

# a matrix without stored entries, in format `S` and with the storage of `proto`
function empty_sparse(::Type{GPUSparseMatrixCSR}, proto, ::Type{Tv}, ::Type{Ti},
                      dims::Dims{2}, ::Type{Tp}=Ti) where {Tv,Ti,Tp}
    GPUSparseMatrixCSR(empty_ptr(proto, Tp, dims[1]), similar(proto, Ti, 0),
                       similar(proto, Tv, 0), dims)
end
function empty_sparse(::Type{GPUSparseMatrixCSC}, proto, ::Type{Tv}, ::Type{Ti},
                      dims::Dims{2}, ::Type{Tp}=Ti) where {Tv,Ti,Tp}
    GPUSparseMatrixCSC(empty_ptr(proto, Tp, dims[2]), similar(proto, Ti, 0),
                       similar(proto, Tv, 0), dims)
end
function empty_sparse(::Type{GPUSparseMatrixCOO}, proto, ::Type{Tv}, ::Type{Ti},
                      dims::Dims{2}, ::Type=Ti) where {Tv,Ti}
    GPUSparseMatrixCOO(similar(proto, Ti, 0), similar(proto, Ti, 0),
                       similar(proto, Tv, 0), dims)
end

Base.zero(A::GPUSparseArray) = similar(A, eltype(A), size(A))

# allocating constructors and `copy` return independent storage; only the raw constructors
# above borrow their buffers
Base.copy(A::GPUSparseMatrixCSR) =
    GPUSparseMatrixCSR(copy(A.rowPtr), copy(A.colVal), copy(A.nzVal), size(A))
Base.copy(A::GPUSparseMatrixCSC) =
    GPUSparseMatrixCSC(copy(A.colPtr), copy(A.rowVal), copy(A.nzVal), size(A))
Base.copy(A::GPUSparseMatrixCOO) =
    GPUSparseMatrixCOO(copy(A.rowInd), copy(A.colInd), copy(A.nzVal), size(A))
Base.copy(x::GPUSparseVector) =
    GPUSparseVector(copy(x.nzInd), copy(x.nzVal), length(x))

# (without the cache, whose contents belong to this matrix and may not be copyable)
Base.deepcopy_internal(A::GPUSparseMatrix, dict::IdDict) =
    sparse_format_type(A)(map(x -> Base.deepcopy_internal(x, dict), sparse_buffers(A))..., size(A))
function Serialization.serialize(s::AbstractSerializer, A::GPUSparseMatrix)
    serialize_type(s, typeof(A))
    serialize(s, (sparse_buffers(A), size(A)))
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{T}) where {T<:GPUSparseMatrix}
    buffers, dims = deserialize(s)
    return (T <: GPUSparseMatrixCSR ? GPUSparseMatrixCSR :
            T <: GPUSparseMatrixCSC ? GPUSparseMatrixCSC : GPUSparseMatrixCOO)(buffers..., dims)
end

# Give `A` the structure and values in `srcs`, which has a buffer for each of its own and may
# hold another number of entries. Every change of the pattern of an existing array goes
# through here. Buffers that cannot be resized (e.g. views) are rejected before anything is
# modified, so that they can still be used for reads and for updating values.
function replace_buffers!(A::Union{GPUSparseArray,SparseMatrixCSC,SparseVector}, srcs)
    dsts = sparse_buffers(A)
    foreach(dsts, srcs) do dst, src
        length(dst) == length(src) || hasmethod(resize!, Tuple{typeof(dst),Int}) ||
            throw(ArgumentError("cannot change the structure of a sparse array with $(nameof(typeof(dst))) buffers"))
    end
    # (a conversion that fails should do so before the array is modified, too. Between the
    # device and the host it happens on the host, whose element type the device may not support)
    srcs = map(dsts, srcs) do dst, src
        eltype(dst) == eltype(src) && return src
        convert_buffer(eltype(dst), dst isa Array ? Array(src) : src)
    end
    A isa GPUSparseArray && reset_sparse_cache!(A)
    foreach(dsts, srcs) do dst, src
        length(dst) == length(src) || resize!(dst, length(src))
        copyto!(dst, src)
    end
    return A
end

# `copyto!` between sparse arrays of the same format replaces the structure of `dst` by
# that of `src`, resizing its buffers, so `dst` must not share them with another array
function copy_sparse!(dst::AbstractSparseArray, src::AbstractSparseArray)
    size(dst) == size(src) ||
        throw(DimensionMismatch("destination has size $(size(dst)), source has size $(size(src))"))
    # (index conversions on the host are checked)
    dst isa GPUSparseArray && check_sparse_nnz(pointer_type(dst), nnz(src))
    dst === src && return dst
    src = Base.mightalias(dst, src) ? copy(src) : src
    return replace_buffers!(dst, sparse_buffers(src))
end
for S in (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC, :GPUSparseMatrixCOO, :GPUSparseVector)
    @eval Base.copyto!(dst::$S, src::$S) = copy_sparse!(dst, src)
end
# the same between the device and the host, for the formats that SparseArrays has
for (S, H) in ((:GPUSparseMatrixCSC, :SparseMatrixCSC), (:GPUSparseVector, :SparseVector))
    @eval begin
        Base.copyto!(dst::$H, src::$S) = copy_sparse!(dst, src)
        Base.copyto!(dst::$S, src::$H) = copy_sparse!(dst, src)
    end
end
# other formats, including those of back-ends, are converted first
Base.copyto!(dst::SparseMatrixCSC, src::AbstractGPUSparseMatrix) =
    copy_sparse!(dst, SparseMatrixCSC(src))


## structural checks

# whether the indices in `ind[first:last]` are sorted, unique and within `1:n`
@inline function valid_slice(ind, first, last, n)
    prev = zero(eltype(ind))
    for k in first:last
        i = @inbounds ind[k]
        (i > prev && i <= n) || return false
        prev = i
    end
    return true
end

@kernel function check_compressed_kernel(valid, ptr, ind, n)
    j = @index(Global, Linear)
    if j < length(ptr)
        first = @inbounds ptr[j]
        last = @inbounds ptr[j+1] - one(first)
        @inbounds valid[j] = first >= 1 && last + 1 >= first && last <= length(ind) &&
                             valid_slice(ind, first, last, n)
    end
end

@kernel function check_coo_kernel(valid, rowInd, colInd, dims)
    k = @index(Global, Linear)
    if k <= length(rowInd)
        i = @inbounds rowInd[k]
        j = @inbounds colInd[k]
        ok = 1 <= i <= dims[1] && 1 <= j <= dims[2]
        if k > 1
            # row-major order without duplicates
            i′ = @inbounds rowInd[k-1]
            j′ = @inbounds colInd[k-1]
            ok &= i′ < i || (i′ == i && j′ < j)
        end
        @inbounds valid[k] = ok
    end
end

"""
    GPUArrays.check_structure(A)

Verify on the device that the sparse array `A` satisfies the invariants of its format
(consistent pointers, sorted and unique indices within bounds), throwing an
`ArgumentError` otherwise. The constructors only check host metadata such as buffer
lengths, so this is useful for testing code that assembles sparse arrays from raw buffers.
"""
function check_structure(A::GPUSparseMatrixCompressed)
    ptr, ind = compressed_ptr(A), compressed_ind(A)
    n = major_dim(A)
    valid = similar(A.nzVal, Bool, n)
    check_compressed_kernel(get_backend(A))(valid, ptr, ind, minor_dim(A); ndrange=n)
    first, last = Array(ptr[[1, end]])
    (first == 1 && last == nnz(A) + 1 && all(valid)) ||
        throw(ArgumentError("invalid $(nameof(typeof(A))) structure"))
    return A
end
function check_structure(A::GPUSparseMatrixCOO)
    valid = similar(A.nzVal, Bool, nnz(A))
    check_coo_kernel(get_backend(A))(valid, A.rowInd, A.colInd, size(A); ndrange=nnz(A))
    all(valid) || throw(ArgumentError("invalid GPUSparseMatrixCOO structure"))
    return A
end
function check_structure(x::GPUSparseVector)
    valid = similar(x.nzVal, Bool, 1)
    ptr = copyto!(similar(x.nzInd, 2), indtype(x)[1, nnz(x) + 1])
    check_compressed_kernel(get_backend(x))(valid, ptr, x.nzInd, length(x); ndrange=1)
    all(valid) || throw(ArgumentError("invalid GPUSparseVector structure"))
    return x
end
