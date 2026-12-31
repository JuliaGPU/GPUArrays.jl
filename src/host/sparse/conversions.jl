# conversions between sparse formats, and to and from the host

## to the host

# the pointers and indices of a compressed matrix, with the single type of a SparseMatrixCSC
function host_indices(A::GPUSparseMatrixCompressed)
    T = promote_type(pointer_type(A), indtype(A))
    return map(x -> convert(Vector{T}, Array(x)), (compressed_ptr(A), compressed_ind(A)))
end
SparseArrays.SparseMatrixCSC(A::GPUSparseMatrixCSC) =
    SparseMatrixCSC(size(A)..., host_indices(A)..., Array(A.nzVal))
# the CSR buffers are those of the transpose in CSC
SparseArrays.SparseMatrixCSC(A::GPUSparseMatrixCSR) =
    permutedims(SparseMatrixCSC(reverse(size(A))..., host_indices(A)..., Array(A.nzVal)), (2, 1))
SparseArrays.SparseMatrixCSC(A::GPUSparseMatrixCOO) =
    sparse(Array(A.rowInd), Array(A.colInd), Array(A.nzVal), size(A)...)
SparseArrays.SparseMatrixCSC(x::GPUSparseVector) = SparseMatrixCSC(SparseVector(x))
SparseArrays.SparseMatrixCSC{Tv}(A::GPUSparseArray) where {Tv} =
    SparseMatrixCSC{Tv}(SparseMatrixCSC(A))
SparseArrays.SparseMatrixCSC{Tv,Ti}(A::GPUSparseArray) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}(SparseMatrixCSC(A))

SparseArrays.SparseVector(x::GPUSparseVector) =
    SparseVector(length(x), Array(x.nzInd), Array(x.nzVal))
SparseArrays.SparseVector{Tv}(x::GPUSparseVector) where {Tv} = SparseVector{Tv}(SparseVector(x))
SparseArrays.SparseVector{Tv,Ti}(x::GPUSparseVector) where {Tv,Ti} =
    SparseVector{Tv,Ti}(SparseVector(x))

host_sparse(A::GPUSparseMatrix) = SparseMatrixCSC(A)
host_sparse(x::GPUSparseVector) = SparseVector(x)

Base.Array(A::GPUSparseArray) = Array(host_sparse(A))
Base.Array{T}(A::GPUSparseArray) where {T} = Array{T}(host_sparse(A))
Base.Array{T,1}(x::GPUSparseVector) where {T} = Array{T,1}(host_sparse(x))
Base.Array{T,2}(A::GPUSparseMatrix) where {T} = Array{T,2}(host_sparse(A))
Base.collect(A::GPUSparseArray) = Array(A)
# (SparseArrays has a scalar loop for any sparse vector)
Base.Vector(x::GPUSparseVector) = Vector(SparseVector(x))

# a dense GPU matrix becomes sparse on the device before its buffers are transferred
# (SparseArrays' constructor would index every element)
SparseArrays.SparseMatrixCSC(A::AbstractGPUMatrix) = SparseMatrixCSC(sparse(A))
SparseArrays.SparseMatrixCSC{T}(A::AbstractGPUMatrix) where {T} =
    SparseMatrixCSC(GPUSparseMatrixCSC{T}(A))
SparseArrays.SparseMatrixCSC{T,Ti}(A::AbstractGPUMatrix) where {T,Ti} =
    SparseMatrixCSC(GPUSparseMatrixCSC{T,Ti}(A))


## `adapt`

# Kernel arguments and other adaptors: convert every buffer. With device vectors, the
# result is the isbits representation that kernels receive. Host buffers give SparseArrays'
# own types where there is one. If no buffer changes the result is the array itself, along with
# its cache.
function Adapt.adapt_structure(to, A::GPUSparseArray)
    buffers = sparse_buffers(A)
    adapted = map(x -> adapt(to, x), buffers)
    return with_storage(A, adapted...)
end
with_storage(A::GPUSparseMatrixCSR, buffers...) =
    buffers === sparse_buffers(A) ? A : GPUSparseMatrixCSR(buffers..., size(A))
with_storage(A::GPUSparseMatrixCSC, buffers...) =
    buffers === sparse_buffers(A) && !(A.nzVal isa Array) ? A : sparse_csc(buffers..., size(A))
with_storage(A::GPUSparseMatrixCOO, buffers...) =
    buffers === sparse_buffers(A) ? A : GPUSparseMatrixCOO(buffers..., size(A))
with_storage(x::GPUSparseVector, buffers...) =
    buffers === sparse_buffers(x) && !(x.nzVal isa Array) ? x : sparse_vector(buffers..., length(x))

# (a SparseMatrixCSC cannot have pointers of another type)
sparse_csc(colPtr::Vector{Ti}, rowVal::Vector{Ti}, nzVal::Vector, dims) where {Ti} =
    SparseMatrixCSC(dims..., colPtr, rowVal, nzVal)
sparse_csc(colPtr, rowVal, nzVal, dims) = GPUSparseMatrixCSC(colPtr, rowVal, nzVal, dims)
sparse_vector(nzInd::Vector, nzVal::Vector, len) = SparseVector(len, nzInd, nzVal)
sparse_vector(nzInd, nzVal, len) = GPUSparseVector(nzInd, nzVal, len)

# Storage types (`adapt(Array, A)`, `adapt(MtlArray, S)`): move the buffers, keeping the
# format, element and index types. The index buffers are allocated like the adapted
# values, so that a target with an element type (`Array{Float32}`, or the
# `CuArray{Float32,1,M}` that `cu` adapts to) only converts the values.
move_buffer(proto::AbstractVector, src::AbstractVector) =
    copyto!(similar(proto, eltype(src), length(src)), src)

function Adapt.adapt_structure(to::Type{<:DenseArray}, A::GPUSparseArray)
    nzVal = adapt(to, A.nzVal)
    inds = Base.front(sparse_buffers(A))
    nzVal === A.nzVal || (inds = map(x -> move_buffer(nzVal, x), inds))
    return with_storage(A, inds..., nzVal)
end

# host sparse arrays to GPU storage, likewise keeping format and types: a CSC matrix stays
# CSC. Adapting never densifies.
function Adapt.adapt_structure(to::Type{<:AbstractGPUArray}, S::SparseMatrixCSC)
    nzVal = adapt(to, nonzeros(S))
    GPUSparseMatrixCSC(move_buffer(nzVal, getcolptr(S)), move_buffer(nzVal, rowvals(S)),
                       nzVal, size(S))
end
function Adapt.adapt_structure(to::Type{<:AbstractGPUArray}, x::SparseVector)
    nzVal = adapt(to, nonzeros(x))
    GPUSparseVector(move_buffer(nzVal, SparseArrays.nonzeroinds(x)), nzVal, length(x))
end

# explicit sparse types (`adapt(MtlSparseMatrixCSR{Float32,Int32}, S)`) are constructors
for S in (:SparseMatrixCSC, :SparseVector, :GPUSparseMatrixCSR, :GPUSparseMatrixCSC,
          :GPUSparseMatrixCOO, :GPUSparseVector)
    @eval Adapt.adapt_structure(::Type{T}, A::$S) where {T<:AbstractGPUSparseArray} = T(A)
end


## between formats

# the generic types do not determine a storage, so they cannot be constructed from host
# arrays: that needs a back-end alias, or `adapt` to a storage type
for S in (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC, :GPUSparseMatrixCOO, :GPUSparseVector)
    @eval function $S(A::Union{SparseMatrixCSC,SparseVector})
        throw(ArgumentError("""$($S)(::$(nameof(typeof(A)))) does not know where to store the result.
                               Use a back-end alias (e.g. `MtlSparseMatrixCSR(S)`), `adapt(MtlArray, S)` to keep the format, or `mtl(S)`/`cu(S)`."""))
    end
end

# the same format: a copy
GPUSparseMatrixCSR(A::GPUSparseMatrixCSR) = copy(A)
GPUSparseMatrixCSC(A::GPUSparseMatrixCSC) = copy(A)
GPUSparseMatrixCOO(A::GPUSparseMatrixCOO) = copy(A)
GPUSparseVector(x::GPUSparseVector) = copy(x)

# between vectors and single-column matrices, as SparseArrays converts them
function GPUSparseVector(A::GPUSparseMatrix)
    size(A, 2) == 1 ||
        throw(DimensionMismatch("a sparse vector can only be constructed from a single-column matrix"))
    return vec(A)
end
function GPUSparseMatrixCSC(x::GPUSparseVector)
    Ti = indtype(x)
    colPtr = copyto!(similar(x.nzInd, 2), Ti[1, nnz(x) + 1])
    GPUSparseMatrixCSC(colPtr, copy(x.nzInd), copy(x.nzVal), (length(x), 1))
end
GPUSparseMatrixCSR(x::GPUSparseVector) = GPUSparseMatrixCSR(GPUSparseMatrixCSC(x))
GPUSparseMatrixCOO(x::GPUSparseVector) = GPUSparseMatrixCOO(GPUSparseMatrixCSR(x))

# typed forms: convert the format, then the element and index types (checking first that
# the result fits, as the conversion may allocate buffers sized by the dimensions)
for S in (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC, :GPUSparseMatrixCOO, :GPUSparseVector)
    @eval begin
        $S{Tv}(A::AbstractGPUSparseArray) where {Tv} = with_eltypes($S(A), Tv)
        $S{Tv}(A::$S) where {Tv} = with_eltypes(A, Tv; copy=true)
        function $S{Tv,Ti}(A::AbstractGPUSparseArray) where {Tv,Ti}
            check_sparse_dims(Ti, size(A))
            check_sparse_nnz(Ti, nnz(A))
            return with_eltypes($S(A), Tv, Ti)
        end
        $S{Tv,Ti}(A::$S) where {Tv,Ti} = with_eltypes(A, Tv, Ti; copy=true)
    end
end

# `A` with the given types of elements, indices and pointers: `A` itself if it has those already,
# unless `copy` is set, and otherwise an array with its own buffers. An index type also applies
# to the pointers; without one, neither changes.
function with_eltypes(A::GPUSparseArray, ::Type{Tv}, ::Type{Ti}, ::Type{Tp}=Ti;
                      copy::Bool=false) where {Tv,Ti,Tp}
    Tv == eltype(A) && Ti == indtype(A) && Tp == pointer_type(A) &&
        return copy ? Base.copy(A) : A
    return sparse_format_type(A)(convert_index_buffers(A, Ti, Tp)...,
                                 convert_buffer(Tv, nonzeros(A)),
                                 A isa GPUSparseVector ? length(A) : size(A))
end
with_eltypes(A::GPUSparseArray, ::Type{Tv}; copy::Bool=false) where {Tv} =
    with_eltypes(A, Tv, indtype(A), pointer_type(A); copy)
sparse_format_type(::GPUSparseMatrixCSR) = GPUSparseMatrixCSR
sparse_format_type(::GPUSparseMatrixCSC) = GPUSparseMatrixCSC
sparse_format_type(::GPUSparseMatrixCOO) = GPUSparseMatrixCOO
sparse_format_type(::GPUSparseVector) = GPUSparseVector

"""
    GPUArrays.generic_regroup(A::GPUSparseMatrixCSR)::GPUSparseMatrixCSC
    GPUArrays.generic_regroup(A::GPUSparseMatrixCSC)::GPUSparseMatrixCSR

Convert between CSR and CSC by regrouping the stored entries along the other dimension, on
the device. This is the generic implementation behind `GPUSparseMatrixCSC(::GPUSparseMatrixCSR)`
and vice versa, which back-ends can call when a vendor routine does not apply.
"""
function generic_regroup(A::GPUSparseMatrixCSR)
    colPtr, rowVal, nzVal = regroup(A.rowPtr, A.colVal, A.nzVal, size(A))
    GPUSparseMatrixCSC(colPtr, rowVal, nzVal, size(A))
end
function generic_regroup(A::GPUSparseMatrixCSC)
    rowPtr, colVal, nzVal = regroup(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))
    GPUSparseMatrixCSR(rowPtr, colVal, nzVal, size(A))
end
GPUSparseMatrixCSC(A::GPUSparseMatrixCSR) = generic_regroup(A)
GPUSparseMatrixCSR(A::GPUSparseMatrixCSC) = generic_regroup(A)

"""
    GPUArrays.generic_expand(A::GPUSparseMatrixCSR)::GPUSparseMatrixCOO
    GPUArrays.generic_compress(A::GPUSparseMatrixCOO)::GPUSparseMatrixCSR

Convert between CSR and COO on the device, which have the same order of stored entries:
expand the row pointers into a row index per entry, or compress them back.
"""
function generic_expand(A::GPUSparseMatrixCSR)
    # (before allocating an index per entry)
    check_sparse_nnz(indtype(A), nnz(A))
    GPUSparseMatrixCOO(expand_ptr(A.rowPtr, nnz(A), indtype(A)), copy(A.colVal), copy(A.nzVal),
                       size(A))
end
function generic_compress(A::GPUSparseMatrixCOO)
    is_canonical(A) || return assemble_coordinates(GPUSparseMatrixCSR, A)
    GPUSparseMatrixCSR(compress(A.rowInd, size(A, 1)), copy(A.colInd), copy(A.nzVal), size(A))
end
GPUSparseMatrixCOO(A::GPUSparseMatrixCSR) = generic_expand(A)
GPUSparseMatrixCSR(A::GPUSparseMatrixCOO) = generic_compress(A)

# CSC ↔ COO through CSR, borrowing the buffers of the intermediate
function GPUSparseMatrixCOO(A::GPUSparseMatrixCSC)
    check_sparse_nnz(indtype(A), nnz(A))
    B = GPUSparseMatrixCSR(A)
    GPUSparseMatrixCOO(expand_ptr(B.rowPtr, nnz(B), indtype(B)), B.colVal, B.nzVal, size(A))
end
function GPUSparseMatrixCSC(A::GPUSparseMatrixCOO)
    is_canonical(A) || return assemble_coordinates(GPUSparseMatrixCSC, A)
    B = GPUSparseMatrixCSR(compress(A.rowInd, size(A, 1)), A.colInd, A.nzVal, size(A))
    generic_regroup(B)
end

# COO matrices have to be sorted, but nothing checks that when they are constructed from
# coordinates. Back-ends used to accept any order in conversions, so sort the entries if needed.
function is_canonical(A::GPUSparseMatrixCOO)
    n = nnz(A)
    n < 2 && return true
    I, J = A.rowInd, A.colInd
    return mapreduce((i, i′, j, j′) -> i < i′ || (i == i′ && j < j′), &,
                     view(I, 1:n-1), view(I, 2:n), view(J, 1:n-1), view(J, 2:n); init=true)
end
assemble_coordinates(::Type{S}, A::GPUSparseMatrixCOO) where {S} =
    assemble_matrix(A.rowInd, A.colInd, A.nzVal, size(A)..., default_combine(eltype(A)), S,
                    indtype(A))
canonicalize(A::GPUSparseMatrix) = A
canonicalize(A::GPUSparseMatrixCOO) =
    is_canonical(A) ? A : assemble_coordinates(GPUSparseMatrixCOO, A)

# The CSR buffers of `A` are the CSC buffers of `permutedims(A)`, and vice versa. (This is not
# `transpose(A)`, which also transposes elements that are blocks.) This borrowed view shares the
# buffers of `A`; it is only used internally, to share kernels between formats, and never
# outlives the operation that creates it.
transpose_view(A::GPUSparseMatrixCSR) =
    GPUSparseMatrixCSC(A.rowPtr, A.colVal, A.nzVal, reverse(size(A)))
transpose_view(A::GPUSparseMatrixCSC) =
    GPUSparseMatrixCSR(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))

# materializing a transpose into the opposite format only copies the buffers
for (W, t) in ((:Transpose, 'T'), (:Adjoint, 'C')),
    (S, S′) in ((:GPUSparseMatrixCSC, :GPUSparseMatrixCSR),
                (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC))

    @eval function $S(A::$W{<:Any,<:$S′})
        B = transpose_view(parent(A))
        op = value_op($t, eltype(B))
        vals = op === identity ? copy(B.nzVal) : op.(B.nzVal)
        $S(map(copy, Base.front(sparse_buffers(B)))..., vals, size(B))
    end
end

Base.convert(::Type{T}, A::AbstractArray) where {T<:AbstractGPUSparseArray} =
    A isa T ? A : T(A)
# (a concrete type, e.g. of a field, has more parameters than the constructors take)
function Base.convert(::Type{T}, A::GPUSparseMatrix) where {T<:GPUSparseMatrix}
    A isa T && return A
    isconcretetype(T) || return T(A)
    S = T <: GPUSparseMatrixCSR ? GPUSparseMatrixCSR :
        T <: GPUSparseMatrixCSC ? GPUSparseMatrixCSC : GPUSparseMatrixCOO
    B = with_eltypes(convert(S, A), eltype(T), eltype(fieldtype(T, 2)), eltype(fieldtype(T, 1)))
    B isa T || throw(ArgumentError("cannot convert a $(typeof(A)) to a $T, which has another type of storage"))
    return B
end


## to dense arrays

# every thread scatters one slice of a compressed matrix into `dst`, indexed linearly
# as an `m`-row matrix
@kernel function densify_compressed_kernel(dst, ptr, ind, nzVal, m, csr::Bool)
    j = @index(Global, Linear)
    if j < length(ptr)
        for k in @inbounds(ptr[j]):@inbounds(ptr[j+1] - one(eltype(ptr)))
            i = @inbounds ind[k]
            row, col = csr ? (j, Int(i)) : (Int(i), j)
            @inbounds dst[(col - 1) * m + row] = nzVal[k]
        end
    end
end

@kernel function densify_coo_kernel(dst, rowInd, colInd, nzVal, m)
    k = @index(Global, Linear)
    if k <= length(nzVal)
        @inbounds dst[(Int(colInd[k]) - 1) * m + rowInd[k]] = nzVal[k]
    end
end

@kernel function densify_vector_kernel(dst, nzInd, nzVal)
    k = @index(Global, Linear)
    if k <= length(nzVal)
        @inbounds dst[nzInd[k]] = nzVal[k]
    end
end

# densify on the device, into the first `length(src)` elements of `dst` (in column-major
# order, like `copyto!` between dense arrays). Every element is written at most once, as COO
# matrices with repeated entries are made canonical first.
function Base.copyto!(dst::AnyGPUArray, src::GPUSparseArray)
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    # (`dst` is cleared before the entries are read)
    src = Base.unalias(dst, src)
    fill!(length(dst) == length(src) ? dst : view(dst, 1:length(src)), zero(eltype(dst)))
    nnz(src) == 0 && return dst
    backend = get_backend(dst)
    if src isa GPUSparseMatrixCompressed
        densify_compressed_kernel(backend)(dst, compressed_ptr(src), compressed_ind(src),
                                           src.nzVal, size(src, 1), src isa GPUSparseMatrixCSR;
                                           ndrange=major_dim(src))
    elseif src isa GPUSparseMatrixCOO
        src = canonicalize(src)
        densify_coo_kernel(backend)(dst, src.rowInd, src.colInd, src.nzVal, size(src, 1);
                                    ndrange=nnz(src))
    else
        densify_vector_kernel(backend)(dst, src.nzInd, src.nzVal; ndrange=nnz(src))
    end
    return dst
end

Base.copyto!(dst::Array, src::GPUSparseArray) = copyto!(dst, Array(src))
# (more specific than SparseArrays' `copyto!(::AbstractVector, ::AbstractSparseVector)`)
Base.copyto!(dst::Vector, src::GPUSparseVector) = copyto!(dst, Array(src))


## from dense arrays

@kernel function split_linear_kernel(rows, cols, lin, m)
    k = @index(Global, Linear)
    if k <= length(lin)
        l = @inbounds lin[k] - 1
        @inbounds rows[k] = (l % m + 1) % eltype(rows)
        @inbounds cols[k] = (l ÷ m + 1) % eltype(cols)
    end
end

# Dense inputs with one or two dimensions. (Adapt's aliases consider the transpose of a vector, or a
# diagonal matrix, to be a vector, and miss the transpose of a matrix with rectangular blocks.)
const GPUDenseTransposed = Union{Transpose{<:Any,<:Union{AnyGPUVector,AnyGPUMatrix}},
                                 Adjoint{<:Any,<:Union{AnyGPUVector,AnyGPUMatrix}}}
const GPUDenseMatrix = Union{AnyGPUMatrix,GPUDenseTransposed}
const GPUDenseVector = Union{AbstractGPUVector,
                             Adapt.WrappedSubArray{<:Any,1,<:AbstractGPUArray},
                             Adapt.WrappedReshapedArray{<:Any,1,<:AbstractGPUArray},
                             Adapt.WrappedReinterpretArray{<:Any,1,<:AbstractGPUArray}}

# (`similar(A)` can have the same wrapper)
unwrap_dense(A) = copyto!(similar(A, eltype(A), size(A)), A)
unwrap_dense(A::AbstractGPUArray) = A
# (`copyto!` from the transpose of another wrapper would use scalar indexing)
unwrap_dense(A::Transpose) = transpose.(permutedims(unwrap_dense(parent(A))))
unwrap_dense(A::Adjoint) = adjoint.(permutedims(unwrap_dense(parent(A))))

# The nonzeros of a dense matrix, in column-major (`major = :col`) or row-major order:
# the sorted major and minor index of every entry, and its value. `findall` visits the
# elements in column-major order, so row-major order comes from a dense transpose.
function dense_entries(A::GPUDenseMatrix, ::Type{Tv}, ::Type{Ti}, major::Symbol) where {Tv,Ti}
    if !(A isa AbstractGPUMatrix)
        B = unwrap_dense(A)
        entries = dense_entries(B, Tv, Ti, major)
        free_buffer!(B)
        return entries
    end
    check_sparse_dims(Ti, size(A))
    B = major === :col ? A : permutedims(A)
    lin = findall(!iszero, vec(B))
    n = length(lin)
    check_sparse_nnz(Ti, n)
    minor_ind = similar(lin, Ti, n)
    major_ind = similar(lin, Ti, n)
    split_linear_kernel(get_backend(lin))(minor_ind, major_ind, lin, size(B, 1); ndrange=n)
    vals = vec(B)[lin]
    B === A || free_buffer!(B)
    free_buffer!(lin)
    return major_ind, minor_ind, eltype(vals) == Tv ? vals : convert_buffer(Tv, vals)
end

function GPUSparseMatrixCSC{Tv,Ti}(A::GPUDenseMatrix) where {Tv,Ti}
    cols, rows, vals = dense_entries(A, Tv, Ti, :col)
    GPUSparseMatrixCSC(compress(cols, size(A, 2)), rows, vals, size(A))
end
function GPUSparseMatrixCSR{Tv,Ti}(A::GPUDenseMatrix) where {Tv,Ti}
    rows, cols, vals = dense_entries(A, Tv, Ti, :row)
    GPUSparseMatrixCSR(compress(rows, size(A, 1)), cols, vals, size(A))
end
function GPUSparseMatrixCOO{Tv,Ti}(A::GPUDenseMatrix) where {Tv,Ti}
    rows, cols, vals = dense_entries(A, Tv, Ti, :row)
    GPUSparseMatrixCOO(rows, cols, vals, size(A))
end
function GPUSparseVector{Tv,Ti}(x::GPUDenseVector) where {Tv,Ti}
    check_sparse_dims(Ti, size(x))
    lin = findall(!iszero, x)
    check_sparse_nnz(Ti, length(lin))
    vals = x[lin]
    GPUSparseVector(convert_index_buffer(Ti, lin),
                    eltype(vals) == Tv ? vals : convert_buffer(Tv, vals), length(x))
end

# like SparseArrays, the index type defaults to `Int`, unless the back-end prefers another
dense_indtype(A) = sparse_indtype(A, Int, max(size(A)..., length(A) + 1))
for (S, D) in ((:GPUSparseMatrixCSR, :GPUDenseMatrix), (:GPUSparseMatrixCSC, :GPUDenseMatrix),
               (:GPUSparseMatrixCOO, :GPUDenseMatrix), (:GPUSparseVector, :GPUDenseVector))
    @eval begin
        $S(A::$D) = $S{eltype(A)}(A)
        $S{Tv}(A::$D) where {Tv} = $S{Tv,dense_indtype(A)}(A)
    end
end

# the format selected by a `fmt` keyword, as CUDA.jl and AMDGPU.jl accept it
sparse_format(fmt::Symbol) =
    fmt === :csc ? GPUSparseMatrixCSC :
    fmt === :csr ? GPUSparseMatrixCSR :
    fmt === :coo ? GPUSparseMatrixCOO :
    throw(ArgumentError("unknown sparse format :$fmt, expected :csc, :csr or :coo"))

"""
    sparse(A::AnyGPUMatrix; fmt=:csc)
    sparse(x::AbstractGPUVector)

The nonzero entries of a dense GPU array, or a wrapper of one, as a sparse array on the same device,
in CSC format (like SparseArrays) or the format selected by `fmt` (`:csc`, `:csr` or `:coo`).
"""
SparseArrays.sparse(A::GPUDenseMatrix; fmt::Symbol=:csc) = sparse_format(fmt)(A)
SparseArrays.sparse(x::GPUDenseVector) = GPUSparseVector(x)
SparseArrays.sparsevec(x::GPUDenseVector) = GPUSparseVector(x)

# a diagonal matrix, like `SparseMatrixCSC(::Diagonal)`
for S in (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC, :GPUSparseMatrixCOO)
    @eval begin
        $S(D::Diagonal{<:Any,<:AnyGPUVector}) = convert($S, spdiagm(D.diag))
        $S{Tv}(D::Diagonal{<:Any,<:AnyGPUVector}) where {Tv} = $S{Tv}($S(D))
        $S{Tv,Ti}(D::Diagonal{<:Any,<:AnyGPUVector}) where {Tv,Ti} = with_eltypes($S(D), Tv, Ti)
    end
end
# (SparseArrays' `sparse` also drops the zeros)
SparseArrays.sparse(D::Diagonal{<:Any,<:AnyGPUVector}; fmt::Symbol=:csc) =
    dropzeros!(sparse_format(fmt)(D))


## transposes

# `A` with its dimensions swapped, in the same format: the other compressed layout of `A`, read
# with reversed dimensions. The elements stay as they are.
Base.permutedims(A::GPUSparseMatrixCSR) = transpose_view(GPUSparseMatrixCSC(A))
Base.permutedims(A::GPUSparseMatrixCSC) = transpose_view(GPUSparseMatrixCSR(A))
Base.permutedims(A::GPUSparseMatrixCOO) = GPUSparseMatrixCOO(transpose_view(GPUSparseMatrixCSC(A)))
function Base.permutedims(A::GPUSparseMatrix, perm)
    Tuple(perm) == (2, 1) && return permutedims(A)
    Tuple(perm) == (1, 2) && return copy(A)
    throw(ArgumentError("no valid permutation of dimensions"))
end

function Base.copy(A::Transpose{<:Any,<:GPUSparseMatrix})
    B = permutedims(parent(A))
    return eltype(B) <: Number ? B : with_values(B, transpose.(nonzeros(B)))
end
function Base.copy(A::Adjoint{<:Any,<:GPUSparseMatrix})
    B = permutedims(parent(A))
    eltype(B) <: Number || return with_values(B, adjoint.(nonzeros(B)))
    eltype(B) <: Real || (B.nzVal .= conj.(B.nzVal))
    return B
end
# `A` with other values, borrowing its index buffers
with_values(A::GPUSparseMatrix, vals) =
    sparse_format_type(A)(Base.front(sparse_buffers(A))..., vals, size(A))

# into any format; the cheap cases (CSR ↔ CSC) are defined above
const GPUSparseMatrixAdjOrTrans = Union{Transpose{<:Any,<:GPUSparseMatrix},
                                        Adjoint{<:Any,<:GPUSparseMatrix}}
for S in (:GPUSparseMatrixCSR, :GPUSparseMatrixCSC, :GPUSparseMatrixCOO)
    @eval begin
        $S(A::GPUSparseMatrixAdjOrTrans) = convert($S, copy(A))
        $S{Tv}(A::GPUSparseMatrixAdjOrTrans) where {Tv} = with_eltypes($S(A), Tv)
        function $S{Tv,Ti}(A::GPUSparseMatrixAdjOrTrans) where {Tv,Ti}
            check_sparse_dims(Ti, size(A))
            check_sparse_nnz(Ti, nnz(parent(A)))
            return with_eltypes($S(A), Tv, Ti)
        end
        # (e.g. `Base.to_power_type` for `transpose(A)^2`; the storage stays that of the parent)
        Base.convert(::Type{T}, A::GPUSparseMatrixAdjOrTrans) where {T<:$S} = convert(T, $S(A))
    end
end


## coordinates

# the coordinates and values of the stored entries, in column-major order like SparseArrays
function SparseArrays.findnz(A::GPUSparseMatrix)
    C = A isa GPUSparseMatrixCSC ? copy(A) : GPUSparseMatrixCSC(A)
    return C.rowVal, expand_ptr(C.colPtr, nnz(C), indtype(C)), C.nzVal
end
SparseArrays.findnz(x::GPUSparseVector) = (copy(x.nzInd), copy(x.nzVal))


## element types

Base.float(A::GPUSparseArray) =
    eltype(A) <: AbstractFloat ? A : with_eltypes(A, float(eltype(A)))
Base.complex(A::GPUSparseArray) =
    eltype(A) <: Complex ? A : with_eltypes(A, complex(eltype(A)))
Base.real(A::GPUSparseArray) = eltype(A) <: Real ? A : real.(A)
Base.imag(A::GPUSparseArray) = eltype(A) <: Real ? zero(A) : imag.(A)

# A sparse array is already sparse, so this is a copy (like `sparse(::SparseMatrixCSC)`)
# unless another matrix format is asked for.
SparseArrays.sparse(A::GPUSparseMatrix; fmt::Symbol=matrix_format_symbol(A)) =
    sparse_format(fmt)(A)
SparseArrays.sparse(x::GPUSparseVector) = copy(x)
SparseArrays.sparsevec(A::GPUSparseMatrix) = vec(A)
