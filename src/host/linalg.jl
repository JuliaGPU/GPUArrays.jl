# integration with LinearAlgebra stdlib

using LinearAlgebra: MulAddMul, wrap, diagm, BlasReal, AbstractTriangular, AdjOrTrans,
                     BlasFloat, BlasComplex, AbstractQ, AdjointQ, QRPackedQ

# GPU-backed members of Base's StridedArray union match LinearAlgebra's BLAS methods,
# but cannot be converted to host pointers. Route them to the generic GPU kernels, or to the
# storage-level `mul!` methods where the back-end can take them (see `strided_view_matmatmul!`).
const StridedGPUSubArray{T,N} = Base.StridedSubArray{T,N,<:AbstractGPUArray}
const AnyStridedGPUArray{T,N} = Union{AbstractGPUArray{T,N},StridedGPUSubArray{T,N}}
const AnyStridedGPUVector{T} = AnyStridedGPUArray{T,1}
const AnyStridedGPUMatrix{T} = AnyStridedGPUArray{T,2}
const AnyStridedGPUVecOrMat{T} = Union{AnyStridedGPUVector{T},AnyStridedGPUMatrix{T}}

## transpose and adjoint

function LinearAlgebra.transpose!(B::AbstractGPUVector, A::AbstractGPUMatrix)
    axes(B,1) == axes(A,2) && axes(A,1) == 1:1 || throw(DimensionMismatch("transpose"))
    copyto!(B, A)
end
function LinearAlgebra.transpose!(B::AbstractGPUMatrix, A::AbstractGPUVector)
    axes(B,2) == axes(A,1) && axes(B,1) == 1:1 || throw(DimensionMismatch("transpose"))
    copyto!(B, A)
end
function LinearAlgebra.adjoint!(B::AbstractGPUVector, A::AbstractGPUMatrix)
    axes(B,1) == axes(A,2) && axes(A,1) == 1:1 || throw(DimensionMismatch("adjoint"))
    isempty(A) && return B
    @kernel function adjoint_kernel!(B, A)
        idx = @index(Global, Linear)
        @inbounds B[idx] = adjoint(A[1, idx])
    end
    adjoint_kernel!(get_backend(B))(B, A; ndrange = size(B))
    B
end
function LinearAlgebra.adjoint!(B::AbstractGPUMatrix, A::AbstractGPUVector)
    axes(B,2) == axes(A,1) && axes(B,1) == 1:1 || throw(DimensionMismatch("adjoint"))
    isempty(A) && return B
    @kernel function adjoint_kernel!(B, A)
        idx = @index(Global, Linear)
        @inbounds B[1, idx] = adjoint(A[idx])
    end
    adjoint_kernel!(get_backend(A))(B, A; ndrange = size(A))
    B
end

LinearAlgebra.transpose!(B::AnyGPUArray, A::AnyGPUArray) = gpu_transpose!(transpose, B, A)
LinearAlgebra.adjoint!(B::AnyGPUArray, A::AnyGPUArray) = gpu_transpose!(adjoint, B, A)
function gpu_transpose!(f, B, A)
    if B isa AnyStridedGPUMatrix && A isa AnyStridedGPUMatrix && eltype(A) == eltype(B) && !isempty(A) &&
       blas_layout(A) && blas_layout(B) && !Base.mightalias(A, B)
        axes(B, 1) == axes(A, 2) && axes(B, 2) == axes(A, 1) || throw(DimensionMismatch(string(f)))
        t = f === transpose ? 'T' : 'C'
        return blas_geam!(t, t, true, A, false, A, B)
    end
    transpose_f!(f, B, A)
end

const TRANSPOSE_TILE = 32
const TRANSPOSE_ROWS = 8

# Each workgroup of TRANSPOSE_TILE × TRANSPOSE_ROWS work-items moves one square tile of `A`
# through local memory, so that both the reads from `A` and the writes to `B` are contiguous
# along the first dimension. Transposing element by element makes one of the two strided.
function transpose_tiled_kernel!(f, B, A)
    TILE, ROWS = TRANSPOSE_TILE, TRANSPOSE_ROWS
    li, lj, _ = KI.get_local_id()
    gi, gj, _ = KI.get_group_id()
    i0 = (gi - 1) * TILE
    j0 = (gj - 1) * TILE
    M, N = size(A)

    # padded so that the transposed read of a tile row hits distinct banks
    tile = KI.localmemory(eltype(A), (TILE + 1, TILE))

    for k in 0:ROWS:(TILE - 1)
        i, j = i0 + li, j0 + lj + k
        if i <= M && j <= N
            @inbounds tile[li, lj + k] = A[i, j]
        end
    end
    KI.barrier(KI.LOCAL_MEM_FENCE)
    for k in 0:ROWS:(TILE - 1)
        i, j = j0 + li, i0 + lj + k
        if i <= N && j <= M
            @inbounds B[i, j] = f(tile[lj + k, li])
        end
    end
    return
end

function transpose_f!(f, B::AnyGPUMatrix{T}, A::AnyGPUMatrix{T}) where T
    axes(B,1) == axes(A,2) && axes(B,2) == axes(A,1) || throw(DimensionMismatch(string(f)))
    # array with size zero dimension
    isempty(A) && return B
    M, N = size(A)
    # tiles must fit in local memory, and pay off only if no dimension is thinner than one
    if isbitstype(T) && sizeof(T) <= 16 && min(M, N) >= TRANSPOSE_TILE
        KI.@launch KI.get_backend(B) workgroupsize=(TRANSPOSE_TILE, TRANSPOSE_ROWS) numgroups=(cld(M, TRANSPOSE_TILE), cld(N, TRANSPOSE_TILE)) transpose_tiled_kernel!(f, B, A)
    else
        @kernel function transpose_kernel!(B, A)
            idx = @index(Global, Cartesian)
            @inbounds B[idx[2], idx[1]] = f(A[idx[1], idx[2]])
        end
        transpose_kernel!(get_backend(B))(B, A; ndrange = size(A))
    end
    B
end

# `copyto!` copies all of the source in linear order into the leading elements of a
# destination of any shape. Only when the shapes match can the wrapper be applied in place.
for (W, f!) in ((:Adjoint, :adjoint!), (:Transpose, :transpose!))
    @eval function Base.copyto!(A::AbstractGPUArray{T,N}, B::$W{T, <:AbstractGPUArray{T,N}}) where {T,N}
        axes(A) == axes(B) && return $f!(A, Base.unalias(A, parent(B)))
        copyto!(A, 1, Base.unalias(A, B), 1, length(B))
    end
end

function Base.copyto!(A::Array{T,N}, B::Adjoint{T, <:AbstractGPUArray{T,N}}) where {T,N}
    copyto!(A, Adjoint(Array(parent(B))))
end
function Base.copyto!(A::Array{T,N}, B::Transpose{T, <:AbstractGPUArray{T,N}}) where {T,N}
    copyto!(A, Transpose(Array(parent(B))))
end

## diagm

LinearAlgebra.diagm(kv::Pair{<:Integer,<:AbstractGPUVector}...) = _gpu_diagm(nothing, kv...)
LinearAlgebra.diagm(m::Integer, n::Integer, kv::Pair{<:Integer,<:AbstractGPUVector}...) = _gpu_diagm((Int(m),Int(n)), kv...)
LinearAlgebra.diagm(v::AbstractGPUVector) = LinearAlgebra.diagm(0 => v)
LinearAlgebra.diagm(m::Integer, n::Integer, v::AbstractGPUVector) = LinearAlgebra.diagm(m, n, 0 => v)

function _gpu_diagm(size, kv::Pair{<:Integer,<:AbstractGPUVector}...)
    A = LinearAlgebra.diagm_container(size, kv...)
    for p in kv
        inds = LinearAlgebra.diagind(A, p.first)
        copyto!(view(A, inds), p.second)
    end
    return A
end

function LinearAlgebra.diagm_container(size, kv::Pair{<:Integer,<:AbstractGPUVector}...)
    T = promote_type(map(x -> eltype(x.second), kv)...)
    U = promote_type(T, typeof(zero(T)))
    A = similar(kv[1].second, U, LinearAlgebra.diagm_size(size, kv...)...)
    fill!(A, zero(U))
    return A
end

function LinearAlgebra.diagm_size(size::Nothing, kv::Pair{<:Integer,<:AbstractGPUVector}...)
    mnmax = mapreduce(x -> length(x.second) + abs(Int(x.first)), max, kv; init=0)
    return mnmax, mnmax
end
function LinearAlgebra.diagm_size(size::Tuple{Int,Int}, kv::Pair{<:Integer,<:AbstractGPUVector}...)
    mmax = mapreduce(x -> length(x.second) - min(0,Int(x.first)), max, kv; init=0)
    nmax = mapreduce(x -> length(x.second) + max(0,Int(x.first)), max, kv; init=0)
    m, n = size
    (m ≥ mmax && n ≥ nmax) || throw(DimensionMismatch(lazy"invalid size=$size"))
    return m, n
end

## trace

function LinearAlgebra.tr(A::AnyGPUMatrix)
    LinearAlgebra.checksquare(A)
    sum(diag(A))
end

## copy upper triangle to lower and vice versa

function LinearAlgebra.copytri!(A::AbstractGPUMatrix, uplo::AbstractChar, conjugate::Bool = false, diag::Bool = false)
    n = LinearAlgebra.checksquare(A)
    if uplo == 'U' && conjugate
        @kernel function U_conj!(_A)
            I = @index(Global, Cartesian)
            i, j = Tuple(I)
            if j + diag > i
                @inbounds _A[j,i] = conj(_A[i,j])
          end
        end
        U_conj!(get_backend(A))(A; ndrange = size(A))
    elseif uplo == 'U' && !conjugate
        @kernel function U_noconj!(_A)
            I = @index(Global, Cartesian)
            i, j = Tuple(I)
            if j + diag > i
                @inbounds _A[j,i] = _A[i,j]
          end
        end
        U_noconj!(get_backend(A))(A; ndrange = size(A))
    elseif uplo == 'L' && conjugate
        @kernel function L_conj!(_A)
            I = @index(Global, Cartesian)
            i, j = Tuple(I)
            if j + diag > i
                @inbounds _A[i,j] = conj(_A[j,i])
            end
        end
        L_conj!(get_backend(A))(A; ndrange = size(A))
    elseif uplo == 'L' && !conjugate
        @kernel function L_noconj!(_A)
            I = @index(Global, Cartesian)
            i, j = Tuple(I)
            if j + diag > i
                @inbounds _A[i,j] = _A[j,i]
            end
        end
        L_noconj!(get_backend(A))(A; ndrange = size(A))
    else
        throw(ArgumentError("uplo argument must be 'U' (upper) or 'L' (lower), got $uplo"))
    end
    A
end

## copy a triangular part of a matrix to another matrix

if isdefined(LinearAlgebra, :copytrito!)
    function LinearAlgebra.copytrito!(B::AbstractGPUMatrix{T}, A::AbstractGPUMatrix{T}, uplo::AbstractChar) where {T}
        LinearAlgebra.BLAS.chkuplo(uplo)
        m,n = size(A)
        m1,n1 = size(B)
        if uplo == 'U'
            if n < m
                (m1 < n || n1 < n) && throw(DimensionMismatch("B of size ($m1,$n1) should have at least size ($n,$n)"))
            else
                (m1 < m || n1 < n) && throw(DimensionMismatch("B of size ($m1,$n1) should have at least size ($m,$n)"))
            end
            length(A) == 0 && return B
            @kernel function U_kernel!(_A, _B)
                I = @index(Global, Cartesian)
                i, j = Tuple(I)
                if j >= i
                    @inbounds _B[i,j] = _A[i,j]
                end
            end
            U_kernel!(get_backend(B))(A, B; ndrange = size(A))
        else  # uplo == 'L'
            if m < n
                (m1 < m || n1 < m) && throw(DimensionMismatch("B of size ($m1,$n1) should have at least size ($m,$m)"))
            else
                (m1 < m || n1 < n) && throw(DimensionMismatch("B of size ($m1,$n1) should have at least size ($m,$n)"))
            end
            length(A) == 0 && return B
            @kernel function L_kernel!(_A, _B)
                I = @index(Global, Cartesian)
                i, j = Tuple(I)
                if j <= i
                    @inbounds _B[i,j] = _A[i,j]
                end
            end
            L_kernel!(get_backend(A))(A, B; ndrange = size(A))
        end
        return B
    end
end

## triangular

# mixed CPU/GPU: B -> A
Base.copyto!(A::Array{T,N}, B::UpperTriangular{T, <:AbstractGPUArray{T,N}}) where {T,N} = copyto!(A, UpperTriangular(Array(parent(B))))
Base.copyto!(A::Array{T,N}, B::LowerTriangular{T, <:AbstractGPUArray{T,N}}) where {T,N} = copyto!(A, LowerTriangular(Array(parent(B))))

# GPU/GPU: B -> A
for W in (:UpperTriangular, :LowerTriangular, :UnitUpperTriangular, :UnitLowerTriangular)
    @eval function Base.copyto!(A::AnyStridedGPUMatrix, B::$W{<:Any,<:Union{AnyStridedGPUMatrix,AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}}})
        axes(A) == axes(B) || return copyto_reshaped!(A, B)
        return structured_copyto!(A, $W(Base.unalias(A, parent(B))))
    end
end

# Copy a wrapper of the same axes through its own `getindex`, so that the kernel never reads the
# entries it hides: they may be uninitialized, or not convertible to the destination's element
# type. Callers unalias the parent, as LinearAlgebra only forwards `dataids` since Julia 1.12.
function structured_copyto!(A, B)
    isempty(A) && return A
    structured_copy_kernel!(get_backend(A))(A, B; ndrange = size(A))
    return A
end
@kernel function structured_copy_kernel!(A, B)
    I = @index(Global, Cartesian)
    @inbounds A[I] = B[I]
end

# Between differently shaped arrays, `copyto!` copies the source in linear order, which the
# structure of a wrapper doesn't map onto. Materialize it first (this also unaliases).
function copyto_reshaped!(A, B)
    isempty(B) && return A
    checkbounds(A, length(B))
    return copyto!(A, 1, copyto!(similar(A, axes(B)), B), 1, length(B))
end
for T in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
    @eval Base.copyto!(A::$T{T, <:AbstractGPUArray{T,N}}, B::$T{T, <:AbstractGPUArray{T,N}}) where {T,N} = $T(copyto!(parent(A), parent(B)))
end

function LinearAlgebra.tril!(A::AbstractGPUMatrix{T}, d::Integer = 0) where T
    isempty(A) && return A
    @kernel function tril_kernel!(_A, _d)
        I = @index(Global, Cartesian)
        i, j = Tuple(I)
        if i < j - _d
            @inbounds _A[i, j] = zero(T)
        end
    end
    tril_kernel!(get_backend(A))(A, d; ndrange = size(A))
    return A
end

function LinearAlgebra.triu!(A::AbstractGPUMatrix{T}, d::Integer = 0) where T
    isempty(A) && return A
    @kernel function triu_kernel!(_A, _d)
        I = @index(Global, Cartesian)
        i, j = Tuple(I)
        if j < i + _d
            @inbounds _A[i, j] = zero(T)
        end
    end
    triu_kernel!(get_backend(A))(A, d; ndrange = size(A))
    return A
end

# check if upper triangular starting from the kth superdiagonal.
function LinearAlgebra.istriu(A::AnyStridedGPUMatrix, k::Integer = 0)
    function mapper(a, I)
        row, col = Tuple(I)
        if col < row + k
            return iszero(a)
        else
            true
        end
    end
    mapreduce(mapper, &, A, eachindex(IndexCartesian(), A); init=true)
end

# check if lower triangular starting from the kth subdiagonal.
function LinearAlgebra.istril(A::AnyStridedGPUMatrix, k::Integer = 0)
    function mapper(a, I)
        row, col = Tuple(I)
        if col > row + k
            return iszero(a)
        else
            true
        end
    end
    mapreduce(mapper, &, A, eachindex(IndexCartesian(), A); init=true)
end

# istriu/istril of triangular wrappers of the opposite triangularity: the generic
# fallbacks in LinearAlgebra scan the wrapper element-by-element, which requires scalar
# indexing. forwarding to the parent ends up in the mapreduce-based methods above, also
# for lazily wrapped parents (via LinearAlgebra's Adjoint/Transpose forwards). needed by
# e.g. 2-arg ldiv!/rdiv! on Julia 1.11.2+, which consult istriu/istril to select the
# solver; LinearAlgebra provides equivalent methods on Julia 1.13+
# (JuliaLang/LinearAlgebra.jl#1265), making these redundant there.
@static if VERSION < v"1.13.0-"
LinearAlgebra.istriu(A::LowerTriangular{<:Any, <:AnyGPUMatrix}, k::Integer = 0) =
    istriu(parent(A), min(k, 1))
LinearAlgebra.istriu(A::UnitLowerTriangular{<:Any, <:AnyGPUMatrix}, k::Integer = 0) =
    k <= 0 && istriu(parent(A), k)
LinearAlgebra.istril(A::UpperTriangular{<:Any, <:AnyGPUMatrix}, k::Integer = 0) =
    istril(parent(A), max(k, -1))
LinearAlgebra.istril(A::UnitUpperTriangular{<:Any, <:AnyGPUMatrix}, k::Integer = 0) =
    k >= 0 && istril(parent(A), k)
end

## uniformscaling

function LinearAlgebra.mul!(out::AnyGPUMatrix{T}, a::Number, B::LinearAlgebra.UniformScaling, α::Number, β::Number) where {T}
    LinearAlgebra.checksquare(out)
    if iszero(β)
        fill!(out, zero(T))
    elseif !isone(β)
        rmul!(out, β)
    end
    s = convert(T, a*B.λ*α)
    if !iszero(s)
        view(out, diagind(out)) .+= s
    end
    return out
end

@static if VERSION >= v"1.12.0-rc"
    import LinearAlgebra: _lscale_add!
    function LinearAlgebra._lscale_add!(C::AnyGPUMatrix, s::Number, X::AnyGPUMatrix, alpha::Number, beta::Number)
        if axes(C) == axes(X)
            if isone(alpha)
                if iszero(beta)
                    @. C = s * X
                else
                    @. C = s * X + C * beta
                end
            else
                if iszero(beta)
                    @. C = s * X * alpha
                else
                    @. C = s * X * alpha + C * beta
                end
            end
        else
            generic_mul!(C, s, X, alpha, beta)
        end
        return C
    end
end

## diagonal

Base.copy(D::Diagonal{T, <:AbstractGPUArray{T, N}}) where {T, N} = Diagonal(copy(D.diag))

# copy only the diagonal; the generic `AnyGPUArray` method would launch a kernel over all
# n^2 entries, calling `setindex!(::Diagonal, ...)` whose error path isn't GPU-compatible
function Base.copyto!(D1::Diagonal{T, <:AbstractGPUArray{T, N}},
                      D2::Diagonal{S, <:AbstractGPUArray{S, M}}) where {T, N, S, M}
    copyto!(D1.diag, D2.diag)
    return D1
end

_isrealandpositive(x) = isreal(x) && real(x) > 0

function LinearAlgebra.cholesky!(D::Diagonal{<:Any, <:AbstractGPUArray},
                                ::NoPivot = NoPivot(); check::Bool = true)
    info = findfirst(!_isrealandpositive, D.diag)
    if isnothing(info)
        D.diag .= sqrt.(D.diag)
        info = 0
    elseif check
        throw(PosDefException(info))
    else
        D.diag[begin:info-1] .= sqrt.(D.diag[begin:info-1])
    end
    return Cholesky(D, 'U', convert(LinearAlgebra.BlasInt, info))
end

function Base.:\(D::Diagonal{<:Any, <:AbstractGPUArray}, B::AbstractGPUVecOrMat)
    z = D.diag .== 0
    if any(z)
        i = findfirst(collect(z))
        throw(SingularException(i))
    else
        return D.diag .\ B
    end
end
function LinearAlgebra.mul!(C::AbstractGPUArray,
                            A::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Diagonal{<:Any, <:AbstractGPUArray})
    C .= zero(eltype(C))
    dc = view(C, LinearAlgebra.diagind(C))
    da = A.diag
    db = B.diag
    d = length(dc)
    length(da) == d || throw(DimensionMismatch("right hand side has $(length(da)) rows but output is $d by $d"))
    length(db) == d || throw(DimensionMismatch("left hand side has $(length(db)) rows but output is $d by $d"))
    @. dc = da * db
    return C
end

function LinearAlgebra.mul!(C::AbstractGPUArray,
                            A::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Diagonal{<:Any, <:AbstractGPUArray},
                            α::Number,
                            β::Number)
    dc = view(C, LinearAlgebra.diagind(C))
    da = A.diag
    db = B.diag
    d = length(dc)
    length(da) == d || throw(DimensionMismatch("right hand side has $(length(da)) rows but output is $d by $d"))
    length(db) == d || throw(DimensionMismatch("left hand side has $(length(db)) rows but output is $d by $d"))
    # C may be uninitialized, so a `β` that is zero has to fill rather than scale
    iszero(β) ? fill!(C, zero(eltype(C))) : rmul!(C, β)
    @. dc += α * da * db
    return C
end
function LinearAlgebra.mul!(C::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Diagonal{<:Any, <:AbstractGPUArray})
    dc = C.diag
    da = A.diag
    db = B.diag
    d = length(dc)
    length(da) == d || throw(DimensionMismatch("right hand side has $(length(da)) rows but output is $d by $d"))
    length(db) == d || throw(DimensionMismatch("left hand side has $(length(db)) rows but output is $d by $d"))
    @. dc = da * db

    return C
end

function LinearAlgebra.mul!(C::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Diagonal{<:Any, <:AbstractGPUArray},
                            α::Number,
                            β::Number)
    dc = C.diag
    da = A.diag
    db = B.diag
    d = length(dc)
    length(da) == d || throw(DimensionMismatch("right hand side has $(length(da)) rows but output is $d by $d"))
    length(db) == d || throw(DimensionMismatch("left hand side has $(length(db)) rows but output is $d by $d"))
    @. dc = α * da * db + β * dc

    return C
end
function LinearAlgebra.mul!(C::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            B::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}}) where {T}
    dc = C.diag
    d  = length(dc)
    m, n   = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    m == d  || throw(DimensionMismatch("left hand side has $m rows but output is $d by $d"))
    n′ == d || throw(DimensionMismatch("right hand side has $n′ cols but output is $d by $d"))
    C_ = A * B
    isdiag(C_) || throw(ErrorException("output matrix must be diagonal"))
    dc .= diag(C_)
    return C
end

function LinearAlgebra.mul!(C::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            B::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            α::Number,
                            β::Number) where {T}
    dc = C.diag
    d  = length(dc)
    m, n   = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    m == d  || throw(DimensionMismatch("left hand side has $m rows but output is $d by $d"))
    n′ == d || throw(DimensionMismatch("right hand side has $n′ cols but output is $d by $d"))
    C_ = @. α * A * B + β * C
    isdiag(C_) || throw(ErrorException("output matrix must be diagonal"))
    dc .= diag(C_)
    return C
end

function LinearAlgebra.mul!(B::AbstractGPUVecOrMat,
                            D::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}}) where {T}
    dd = D.diag
    d = length(dd)
    m, n = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    m == d || throw(DimensionMismatch("right hand side has $m rows but D is $d by $d"))
    (m, n) == (m′, n′) || throw(DimensionMismatch("expect output to be $m by $n, but got $m′ by $n′"))
    if B isa AbstractGPUMatrix && A isa AbstractGPUMatrix && Base.allequal(map(eltype, (A, B, dd))) &&
       !isempty(B) && !Base.mightalias(B, dd) && (B === A || !Base.mightalias(B, A))
        return blas_dgmm!('L', A, dd, B)
    end
    @. B = dd * A
    B
end

function LinearAlgebra.mul!(B::AbstractGPUVecOrMat,
                            D::Diagonal{<:Any, <:AbstractGPUArray},
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            α::Number,
                            β::Number) where {T}
    dd = D.diag
    d = length(dd)
    m, n = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    m == d || throw(DimensionMismatch("right hand side has $m rows but D is $d by $d"))
    (m, n) == (m′, n′) || throw(DimensionMismatch("expect output to be $m by $n, but got $m′ by $n′"))
    @. B = α * dd * A + β * B

    B
end

function LinearAlgebra.mul!(B::AbstractGPUVecOrMat,
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            D::Diagonal{<:Any, <:AbstractGPUArray}) where {T}
    dd = D.diag
    d = length(dd)
    m, n = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    n == d || throw(DimensionMismatch("left hand side has $n columns but D is $d by $d"))
    (m, n) == (m′, n′) || throw(DimensionMismatch("expect output to be $m by $n, but got $m′ by $n′"))
    if B isa AbstractGPUMatrix && A isa AbstractGPUMatrix && Base.allequal(map(eltype, (A, B, dd))) &&
       !isempty(B) && !Base.mightalias(B, dd) && (B === A || !Base.mightalias(B, A))
        return blas_dgmm!('R', A, dd, B)
    end
    ddT = transpose(dd)
    @. B = A * ddT

    B
end

function LinearAlgebra.mul!(B::AbstractGPUVecOrMat,
                            A::Union{AbstractGPUArray, Adjoint{T,<:AbstractGPUArray{T}}, Transpose{T,<:AbstractGPUArray{T}}},
                            D::Diagonal{<:Any, <:AbstractGPUArray},
                            α::Number,
                            β::Number) where {T}
    dd = D.diag
    d = length(dd)
    m, n = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    n == d || throw(DimensionMismatch("left hand side has $n columns but D is $d by $d"))
    (m, n) == (m′, n′) || throw(DimensionMismatch("expect output to be $m by $n, but got $m′ by $n′"))
    ddT = transpose(dd)
    @. B = α * A * ddT + β * B

    B
end

LinearAlgebra.lmul!(D::Diagonal{<:Any,<:AbstractGPUVector}, B::AbstractGPUMatrix) = mul!(B, D, B)
LinearAlgebra.rmul!(A::AbstractGPUMatrix, D::Diagonal{<:Any,<:AbstractGPUVector}) = mul!(A, A, D)
# update the parent, as broadcasting into a wrapper isn't supported
function LinearAlgebra.lmul!(D::Diagonal{<:Any,<:AbstractGPUVector}, B::AdjOrTrans{<:Any,<:AbstractGPUMatrix})
    (n = length(D.diag)) == size(B, 1) ||
        throw(DimensionMismatch(lazy"right hand side has $(size(B, 1)) rows but D is $n by $n"))
    P = parent(B)
    P .= P .* (B isa Adjoint ? adjoint(D.diag) : transpose(D.diag))
    return B
end
function LinearAlgebra.rmul!(A::AdjOrTrans{<:Any,<:AbstractGPUMatrix}, D::Diagonal{<:Any,<:AbstractGPUVector})
    (n = length(D.diag)) == size(A, 2) ||
        throw(DimensionMismatch(lazy"left hand side has $(size(A, 2)) columns but D is $n by $n"))
    P = parent(A)
    P .= (A isa Adjoint ? conj.(D.diag) : D.diag) .* P
    return A
end

function LinearAlgebra.inv(D::Diagonal{<:Any,<:AbstractGPUVector})
    any(iszero, D.diag) && throw(SingularException(findfirst(iszero, D.diag)))
    Diagonal(inv.(D.diag))
end

function gpu_rdiv!(B, A, D::Diagonal)
    n = size(A, 2)
    (k = length(D.diag)) == n || throw(DimensionMismatch(lazy"left hand side has $n columns but D is $k by $k"))
    any(iszero, D.diag) && throw(SingularException(findfirst(iszero, D.diag)))
    B .= A ./ (A isa AbstractVector ? D.diag : transpose(D.diag))
end
# less specific than the back-ends' methods for their arrays and any Diagonal
LinearAlgebra.rdiv!(A::AnyStridedGPUVecOrMat, D::Diagonal) = gpu_rdiv!(A, A, D)
Base.:(/)(A::Union{AnyStridedGPUVecOrMat,AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}}, D::Diagonal) =
    gpu_rdiv!(similar(A, typeof(oneunit(eltype(A)) / oneunit(eltype(D)))), A, D)

Base.Array(D::Diagonal{<:Any,<:AbstractGPUVector}) = Matrix(Diagonal(Array(D.diag)))

function LinearAlgebra.ldiv!(B::AbstractGPUVecOrMat,
                              D::Diagonal{<:Any, <:AbstractGPUArray},
                              A::AbstractGPUVecOrMat)
    dd = D.diag
    d = length(dd)
    m, n = size(A, 1), size(A, 2)
    m′, n′ = size(B, 1), size(B, 2)
    m == d || throw(DimensionMismatch("right hand side has $m rows but D is $d by $d"))
    (m, n) == (m′, n′) || throw(DimensionMismatch("expect output to be $m by $n, but got $m′ by $n′"))
    z = dd .== 0
    if any(z)
        i = findfirst(collect(z))
        throw(SingularException(i))
    else
        B .= dd .\ A
    end
    B
end

## determinants

# LinearAlgebra's methods for factorizations and triangular matrices walk the diagonal and
# the pivots element by element. Reduce over them instead, so that `det`, `logdet` and
# `logabsdet` work with any back-end whose factorizations keep their factors on the device.
# Products use `mapreduce(f, *, ...)` rather than `prod`, which would widen small integers.

_odd_permutation(ipiv) = isodd(count(ipiv .!= (1:length(ipiv))))

function LinearAlgebra.det(F::LU{T, <:AnyGPUMatrix}) where T
    LinearAlgebra.checksquare(F)
    issuccess(F) || return zero(T)
    s = _odd_permutation(F.ipiv) ? -one(T) : one(T)
    return mapreduce(identity, *, diag(F.factors); init=one(T)) * s
end

function LinearAlgebra.logabsdet(F::LU{T, <:AnyGPUMatrix}) where T
    LinearAlgebra.checksquare(F)
    issuccess(F) || return log(zero(real(T))), log(one(T))
    d = diag(F.factors)
    abs_det = mapreduce(x -> log(abs(x)), +, d; init=zero(real(T)))
    s = _odd_permutation(F.ipiv) ? -one(real(T)) : one(real(T))
    return abs_det, s * mapreduce(sign, *, d; init=one(T))
end

LinearAlgebra.det(C::Cholesky{T, <:AnyGPUMatrix}) where T =
    mapreduce(x -> real(x)^2, *, diag(C.factors); init=one(real(T)))

function LinearAlgebra.logdet(C::Cholesky{T, <:AnyGPUMatrix}) where T
    dd = mapreduce(x -> log(real(x)), +, diag(C.factors); init=zero(real(T)))
    return dd + dd
end

function LinearAlgebra.logabsdet(A::Union{UpperTriangular{T, <:AnyGPUMatrix},
                                          LowerTriangular{T, <:AnyGPUMatrix}}) where T
    d = diag(parent(A))
    abs_det = mapreduce(x -> log(abs(x)), +, d; init=zero(real(T)))
    return abs_det, mapreduce(sign, *, d; init=one(T))
end

## matrix multiplication

const AnyStridedGPUMatrixOperand{T} = Union{
    AnyStridedGPUMatrix{T},
    Adjoint{T,<:AnyStridedGPUMatrix{T}},
    Transpose{T,<:AnyStridedGPUMatrix{T}},
    Symmetric{T,<:AnyStridedGPUMatrix{T}},
    Hermitian{T,<:AnyStridedGPUMatrix{T}},
}
const AnyStridedGPUVecOrMatOperand{T} = Union{
    AnyStridedGPUVector{T},
    AnyStridedGPUMatrixOperand{T},
}

has_strided_gpu_view(As...) =
    any(A -> LinearAlgebra._unwrap(A) isa StridedGPUSubArray, As)

# Back-ends overload the storage-level `mul!` to call their vendor library. Their gemm wrappers
# accept views, but some pass `stride(X, 2)` as the leading dimension without validating the
# layout, so only forward views that are valid BLAS operands: unit row stride and a leading
# dimension of at least the number of rows (which rules out reversed columns). Not every
# back-end checks dimensions either, so leave mismatches to the generic kernel to report.
# Symmetric and Hermitian operands and products with a vector keep the generic kernels, as not
# every back-end accepts views for those.
blas_compatible(X) =
    X isa AbstractMatrix && stride(X, 1) == 1 && stride(X, 2) >= max(1, size(X, 1))

function strided_view_matmatmul!(C, A, B, a, b)
    tA, tB = LinearAlgebra.wrapper_char(A), LinearAlgebra.wrapper_char(B)
    pA, pB = LinearAlgebra._unwrap(A), LinearAlgebra._unwrap(B)
    if tA in ('N', 'T', 'C') && tB in ('N', 'T', 'C') && all(blas_compatible, (C, pA, pB)) &&
       size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2))
        return LinearAlgebra.mul!(C, tA, tB, pA, pB, a, b)
    end
    return generic_matmatmul!(C, A, B, a, b)
end

# Intercept before LinearAlgebra unwraps operands and dispatches to backend BLAS methods. The
# signatures also cover view-free products to avoid overlapping methods for each possible view
# position; those calls are sent back through LinearAlgebra's original implementation.
@static if VERSION < v"1.11"
@inline function LinearAlgebra.mul!(C::AnyStridedGPUVector, A::AnyStridedGPUMatrixOperand,
                            B::AnyStridedGPUVector, a::Number, b::Number)
    if has_strided_gpu_view(C, A, B)
        return generic_matmatmul!(C, A, B, a, b)
    end
    invoke(LinearAlgebra.mul!,
           Tuple{AbstractVector,LinearAlgebra.AbstractVecOrMat,AbstractVector,Number,Number},
           C, A, B, a, b)
    return C
end

@inline function LinearAlgebra.mul!(C::AnyStridedGPUMatrix, A::AnyStridedGPUVecOrMatOperand,
                            B::AnyStridedGPUVecOrMatOperand, a::Number, b::Number)
    if has_strided_gpu_view(C, A, B)
        return strided_view_matmatmul!(C, A, B, a, b)
    end
    invoke(LinearAlgebra.mul!,
           Tuple{AbstractMatrix,LinearAlgebra.AbstractVecOrMat,
                 LinearAlgebra.AbstractVecOrMat,Number,Number},
           C, A, B, a, b)
    return C
end
else
@inline function LinearAlgebra._mul!(C::AnyStridedGPUVector, A::AnyStridedGPUMatrixOperand,
                             B::AnyStridedGPUVector, a::Number, b::Number)
    if has_strided_gpu_view(C, A, B)
        return generic_matmatmul!(C, A, B, a, b)
    end
    invoke(LinearAlgebra._mul!,
           Tuple{AbstractVector,LinearAlgebra.AbstractVecOrMat,AbstractVector,Number,Number},
           C, A, B, a, b)
    return C
end

@inline function LinearAlgebra._mul!(C::AnyStridedGPUMatrix, A::AnyStridedGPUVecOrMatOperand,
                             B::AnyStridedGPUVecOrMatOperand, a::Number, b::Number)
    if has_strided_gpu_view(C, A, B)
        return strided_view_matmatmul!(C, A, B, a, b)
    end
    invoke(LinearAlgebra._mul!,
           Tuple{AbstractMatrix,LinearAlgebra.AbstractVecOrMat,
                 LinearAlgebra.AbstractVecOrMat,Number,Number},
           C, A, B, a, b)
    return C
end
end

blas_overlap(C, A, B) = Base.mightalias(C, A) || Base.mightalias(C, B)

# Storage-level products below LinearAlgebra's 5-argument `mul!`. They check the operands and
# select a BLAS routine, which back-ends implement through the `blas_*` hooks. Back-ends that
# still overload these signatures for their own array types bypass that.
function LinearAlgebra.mul!(C::AnyStridedGPUVector, tA::AbstractChar, A::AnyStridedGPUMatrix, B::AnyStridedGPUVector, a::Number, b::Number)
    tA = Char(tA)
    mA, nA = tA == 'N' ? size(A) : reverse(size(A))
    nA == length(B) || throw(DimensionMismatch(lazy"second dimension of A, $nA, does not match length of B, $(length(B))"))
    mA == length(C) || throw(DimensionMismatch(lazy"first dimension of A, $mA, does not match length of C, $(length(C))"))
    C === B && throw(ArgumentError("output vector must not be aliased with input vector"))
    mA == 0 && return C
    (nA == 0 || iszero(a)) && return LinearAlgebra._rmul_or_fill!(C, b)

    T = eltype(C)
    α, β = blas_scalar(T, a), blas_scalar(T, b)
    if blas_scalars(T, α, β) && all(blas_layout, (A, B, C)) && !blas_overlap(C, A, B)
        if tA in ('N', 'T', 'C')
            return blas_gemv!(tA, α, A, B, β, C)
        elseif eltype(A) == eltype(B) == T
            if tA in ('S', 's')
                return blas_symv!(tA == 'S' ? 'U' : 'L', α, A, B, β, C)
            elseif tA in ('H', 'h')
                return blas_hemv!(tA == 'H' ? 'U' : 'L', α, A, B, β, C)
            end
        end
    end

    Cm = reshape(C, length(C), 1)
    Bm = reshape(B, length(B), 1)
    # reshaping a non-contiguous view yields a `ReshapedArray`, which the storage-level
    # methods don't accept, so multiply those vectors with the generic kernel directly
    if Cm isa AnyStridedGPUMatrix && Bm isa AnyStridedGPUMatrix
        LinearAlgebra.mul!(Cm, tA, 'N', A, Bm, a, b)
    else
        generic_matmatmul!(C, tA, 'N', A, B, a, b)
    end
    return C
end

function LinearAlgebra.mul!(C::AnyStridedGPUVecOrMat, tA, tB, A::AnyStridedGPUVecOrMat, B::AnyStridedGPUVecOrMat, a::Number, b::Number)
    tA, tB = Char(tA), Char(tB)
    mA, nA = size(A, tA == 'N' ? 1 : 2), size(A, tA == 'N' ? 2 : 1)
    mB, nB = size(B, tB == 'N' ? 1 : 2), size(B, tB == 'N' ? 2 : 1)
    nA == mB || throw(DimensionMismatch(lazy"A has dimensions ($mA,$nA) but B has dimensions ($mB,$nB)"))
    size(C, 1) == mA && size(C, 2) == nB ||
        throw(DimensionMismatch(lazy"C has dimensions $(size(C)), should have ($mA,$nB)"))
    (C === A || B === C) && throw(ArgumentError("output matrix must not be aliased with input matrix"))
    (mA == 0 || nA == 0 || nB == 0 || iszero(a)) && return LinearAlgebra._rmul_or_fill!(C, b)

    T = eltype(C)
    α, β = blas_scalar(T, a), blas_scalar(T, b)
    if all(blas_matrix_layout, (A, B, C)) && !blas_overlap(C, A, B)
        # only gemm takes mixed eltypes and scalars, e.g. for vendor mixed-precision routines
        homogeneous = eltype(A) == eltype(B) == T && blas_scalars(T, α, β)
        if homogeneous && A === B && C isa AbstractGPUMatrix && iszero(β) &&
           'N' in (tA, tB) && (tA == 'N' ? tB : tA) in ('T', 'C')
            t = tA == 'N' ? tB : tA
            if T <: Complex && t == 'C'
                if isreal(α)
                    blas_herk!('U', tA == 'N' ? 'N' : 'C', real(α), A, real(β), C)
                    return LinearAlgebra.copytri!(C, 'U', true)
                end
            else
                blas_syrk!('U', tA == 'N' ? 'N' : 'T', α, A, β, C)
                return LinearAlgebra.copytri!(C, 'U')
            end
        end
        if tA in ('N', 'T', 'C') && tB in ('N', 'T', 'C')
            return blas_gemm!(tA, tB, α, A, B, β, C)
        elseif homogeneous
            if (tA == 'S' || tA == 's') && tB == 'N'
                return blas_symm!('L', tA == 'S' ? 'U' : 'L', α, A, B, β, C)
            elseif (tB == 'S' || tB == 's') && tA == 'N'
                return blas_symm!('R', tB == 'S' ? 'U' : 'L', α, B, A, β, C)
            elseif (tA == 'H' || tA == 'h') && tB == 'N'
                return blas_hemm!('L', tA == 'H' ? 'U' : 'L', α, A, B, β, C)
            elseif (tB == 'H' || tB == 'h') && tA == 'N'
                return blas_hemm!('R', tB == 'H' ? 'U' : 'L', α, B, A, β, C)
            end
        end
    end

    generic_matmatmul!(C, tA, tB, A, B, a, b)
end

# Julia < 1.13 dispatches on the non-public `generic_matvecmul!` and `generic_matmatmul!`,
# which JuliaLang/LinearAlgebra.jl#1671 superseded by the `mul!` methods above. Forward from
# the old names, both the alpha/beta variants (1.12) and the ones taking a final MulAddMul
# (1.10 and 1.11).
@static if VERSION < v"1.13.0-rc4"
    LinearAlgebra.generic_matvecmul!(C::AnyStridedGPUVector, tA::AbstractChar, A::AnyStridedGPUMatrix, B::AnyStridedGPUVector, a::Number, b::Number) =
        LinearAlgebra.mul!(C, tA, A, B, a, b)
    LinearAlgebra.generic_matvecmul!(C::AnyStridedGPUVector, tA::AbstractChar, A::AnyStridedGPUMatrix, B::AnyStridedGPUVector, _add::MulAddMul = MulAddMul()) =
        LinearAlgebra.mul!(C, tA, A, B, _add.alpha, _add.beta)
    LinearAlgebra.generic_matmatmul!(C::AnyStridedGPUVecOrMat, tA, tB, A::AnyStridedGPUVecOrMat, B::AnyStridedGPUVecOrMat, a::Number, b::Number) =
        LinearAlgebra.mul!(C, tA, tB, A, B, a, b)
    LinearAlgebra.generic_matmatmul!(C::AnyStridedGPUVecOrMat, tA, tB, A::AnyStridedGPUVecOrMat, B::AnyStridedGPUVecOrMat, _add::MulAddMul = MulAddMul()) =
        LinearAlgebra.mul!(C, tA, tB, A, B, _add.alpha, _add.beta)
end

# the `(trans, uplo, diag)` operand of the tiled matmul kernel, and the matrix it reads
function tri_operand(W::AbstractTriangular)
    P = parent(W)
    trans = Char(wrapper_char(P))
    trans in ('N', 'T', 'C') || return nothing, P
    upper = W isa Union{UpperTriangular, UnitUpperTriangular}
    uplo = upper == (trans == 'N') ? 'U' : 'L'
    diag = W isa Union{UnitUpperTriangular, UnitLowerTriangular} ? 'U' : 'N'
    (trans, uplo, diag), _unwrap(P)
end

# triangular × triangular matmul: C = α·(A·B) + β·C, with both A and B triangular.
# Shared by the version-specific LinearAlgebra entry points below, which differ only in how
# α/β arrive (raw scalars on ≥1.12, a MulAddMul on older). The wrapper type — not the data —
# fixes which triangle holds the nonzeros, so we read it with a plain `isa` check.
function _triangular_matmatmul!(C::AnyStridedGPUVecOrMat{R}, A::AbstractTriangular, B::AbstractTriangular, alpha::Number, beta::Number) where {R}
    if size(A,2) != size(B,1)
        throw(DimensionMismatch(lazy"matrix A has dimensions $(size(A)), matrix B has dimensions $(size(B))"))
    end
    if size(C,1) != size(A,1) || size(C,2) != size(B,2)
        throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs $((size(A,1),size(B,2)))"))
    end
    if isempty(A) || isempty(B)
        return fill!(C, zero(R))
    end
    opA, pA = tri_operand(A)
    opB, pB = tri_operand(B)
    if opA !== nothing && opB !== nothing && pA isa AnyStridedGPUMatrix && pB isa AnyStridedGPUMatrix
        pA, pB = Base.unalias(C, pA), Base.unalias(C, pB)
        return tiled_matmatmul!(C, opA, opB, pA, pB, alpha, beta)
    end
    upperA = A isa Union{UnitUpperTriangular, UpperTriangular}
    @kernel function trimatmul(C, A, B, alpha, beta)
        idx = @index(Global, Linear)
        assume.(size(C) .> 0)
        i, j = @inbounds Tuple(CartesianIndices(C)[idx])..., 1
        l, m, n = size(A, 1), size(B, 1), size(B, 2)

        @inbounds if i <= l && j <= n
            z2 = zero(A[i, 1]*B[1, j] + A[i, 1]*B[1, j])
            Cij = convert(promote_type(R, typeof(z2)), z2)
            Cij = muladd(A[i,i], B[i,j], Cij)
            for k in (upperA ? (i + 1) : 1):(upperA ? m : (i - 1))
                Cij = muladd(A[i,k], B[k,j], Cij)
            end
            # treat C as write-only when beta is zero (it may hold NaN/Inf)
            C[i,j] = iszero(beta) ? alpha * Cij : alpha * Cij + beta * C[i,j]
        end
    end
    trimatmul(get_backend(C))(C, A, B, alpha, beta; ndrange = length(C))
    return C
end

@static if VERSION ≥ v"1.12.0-rc"
    # we need to use the generic wrapper to avoid dispatch to the 2x2or3x3 method
    using LinearAlgebra: generic_matmatmul_wrapper!, BlasFlag
    # The wrappers hand strided GPU arrays back to the storage-level product. Before Julia 1.13
    # that is still the legacy name, which back-ends released for those versions overload.
    @static if VERSION < v"1.13.0-rc4"
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta) =
            LinearAlgebra.generic_matmatmul!(C, tA, tB, A, B, alpha, beta)
    else
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta) =
            LinearAlgebra.mul!(C, tA, tB, A, B, alpha, beta)
    end
    function LinearAlgebra.generic_matmatmul_wrapper!(C::AnyStridedGPUMatrix{T}, tA::AbstractChar, tB::AbstractChar, A::AnyStridedGPUVecOrMat{T}, B::AnyStridedGPUVecOrMat{T}, alpha::Number, beta::Number, val::LinearAlgebra.BlasFlag.SyrkHerkGemm) where {T}
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta)
    end
    # Symmetric/Hermitian inputs with BLAS eltypes would otherwise dispatch to BLAS.symm!/
    # hemm!: GPU arrays are DenseArrays, so they match the StridedMatrix{<:BlasFloat} methods
    function LinearAlgebra.generic_matmatmul_wrapper!(C::AnyStridedGPUMatrix{T}, tA::AbstractChar, tB::AbstractChar, A::AnyStridedGPUVecOrMat{T}, B::AnyStridedGPUVecOrMat{T}, alpha::Number, beta::Number, val::LinearAlgebra.BlasFlag.SymmHemmGeneric) where {T}
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta)
    end
    # Julia 1.13 added a method for this flag alone, e.g. for `Symmetric(A) * B'`, which is
    # ambiguous with the one above
    function LinearAlgebra.generic_matmatmul_wrapper!(C::AnyStridedGPUMatrix{T}, tA::AbstractChar, tB::AbstractChar, A::AnyStridedGPUVecOrMat{T}, B::AnyStridedGPUVecOrMat{T}, alpha::Number, beta::Number, val::Val{LinearAlgebra.BlasFlag.NONE}) where {T}
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta)
    end
    function LinearAlgebra.generic_matmatmul_wrapper!(C::AnyStridedGPUMatrix{Complex{T}}, tA::AbstractChar, tB::AbstractChar, A::AnyStridedGPUVecOrMat{Complex{T}}, B::AnyStridedGPUVecOrMat{T}, alpha::Number, beta::Number, val::Val{LinearAlgebra.BlasFlag.GEMM}) where T<:Union{Float32, Float64}
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta)
    end
    function LinearAlgebra.generic_matmatmul_wrapper!(C::AnyStridedGPUMatrix{Complex{T}}, tA::AbstractChar, tB::AbstractChar, A::AnyStridedGPUVecOrMat{T}, B::AnyStridedGPUVecOrMat{Complex{T}}, alpha::Number, beta::Number, val::Val{LinearAlgebra.BlasFlag.GEMM}) where T<:Union{Float32, Float64}
        storage_matmatmul!(C, tA, tB, A, B, alpha, beta)
    end
    # Julia 1.12 introduced generic_mul! for scalar * array operations
    function LinearAlgebra.generic_mul!(C::AbstractGPUVecOrMat, X::AbstractGPUVecOrMat, s::Number, alpha::Number, beta::Number)
        if length(C) != length(X)
            throw(DimensionMismatch(lazy"first array has length $(length(C)) which does not match the length of the second, $(length(X))."))
        end
        @. C = X * s * alpha + C * beta
        return C
    end
    function LinearAlgebra.generic_mul!(C::AbstractGPUVecOrMat, s::Number, X::AbstractGPUVecOrMat, alpha::Number, beta::Number)
        if length(C) != length(X)
            throw(DimensionMismatch(lazy"first array has length $(length(C)) which does not match the length of the second, $(length(X))."))
        end
        @. C = s * X * alpha + C * beta
        return C
    end
    LinearAlgebra._generic_matmatmul_nonadjtrans!(C::AbstractGPUVecOrMat, A::AbstractTriangular, B::AbstractTriangular, alpha::Number, beta::Number) =
        _triangular_matmatmul!(C, A, B, alpha, beta)
end

@static if VERSION < v"1.11.0-rc"
    LinearAlgebra._generic_matmatmul!(C::AbstractGPUVecOrMat, tA::Char, tB::Char, A::AbstractTriangular, B::AbstractTriangular, add::LinearAlgebra.MulAddMul) =
        _triangular_matmatmul!(C, A, B, add.alpha, add.beta)
end

@static if v"1.11.0-rc" < VERSION < v"1.12.0-rc"
    LinearAlgebra._generic_matmatmul!(C::AbstractGPUVecOrMat, A::AbstractTriangular, B::AbstractTriangular, add::LinearAlgebra.MulAddMul) =
        _triangular_matmatmul!(C, A, B, add.alpha, add.beta)
end

tri_trans(tfun::Function) =
    tfun === identity ? 'N' : tfun === transpose ? 'T' : tfun === adjoint ? 'C' : error("Not supported")

function generic_trimatmul!(C::AnyStridedGPUVecOrMat{R}, uploc, isunitc, tfun::Function, A::AnyStridedGPUMatrix{T}, B::AbstractVecOrMat{S}) where {T,S,R}
    if size(A,2) != size(B,1)
        throw(DimensionMismatch(lazy"matrix A has dimensions $(size(A)), matrix B has dimensions $(size(B))"))
    end
    if size(C,1) != size(A,1) || size(C,2) != size(B,2)
        throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs $((size(A,1),size(B,2)))"))
    end
    if isempty(A) || isempty(B)
        return fill!(C, zero(R))
    end
    # lmul! passes C === B, but the kernel computes all of C in parallel
    A, B = Base.unalias(C, A), Base.unalias(C, B)
    opA = (tri_trans(tfun), Char(uploc), Char(isunitc))
    tiled_matmatmul!(C, opA, 'N', A, B, MulAddMul())
end

function generic_mattrimul!(C::AnyStridedGPUVecOrMat{R}, uploc, isunitc, tfun::Function, A::AbstractVecOrMat{T}, B::AnyStridedGPUMatrix{S}) where {T,S,R}
    if size(A,2) != size(B,1)
        throw(DimensionMismatch(lazy"matrix A has dimensions $(size(A)), matrix B has dimensions $(size(B))"))
    end
    if size(C,1) != size(A,1) || size(C,2) != size(B,2)
        throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs $((size(A,1),size(B,2)))"))
    end
    if isempty(A) || isempty(B)
        return fill!(C, zero(R))
    end
    # rmul! passes C === A, but the kernel computes all of C in parallel
    A, B = Base.unalias(C, A), Base.unalias(C, B)
    opB = (tri_trans(tfun), Char(uploc), Char(isunitc))
    tiled_matmatmul!(C, 'N', opB, A, B, MulAddMul())
end

# blocked triangular solves: one workgroup solves each diagonal block, then a matrix product
# updates the remaining rows (or columns). that product goes through the storage-level `mul!`,
# so back-ends route it to their vendor gemm where they have one. unlike LinearAlgebra's generic
# implementation, a zero diagonal element yields Infs/NaNs instead of throwing a
# SingularException, like vendor BLAS.
const TRSM_BLOCK = 64

@inline op_getindex(A, tf, i, j) = tf === identity ? (@inbounds A[i, j]) : tf(@inbounds A[j, i])

# solve op(A)[o+1:o+m, o+1:o+m] \ X[o+1:o+m, :] (left) or X[:, o+1:o+m] / op(A)[...] (right)
# in place. each work-item holds one element of X, at position `p` within the block
function trsm_block_kernel!(X, A, tf, o, m, ::Val{left}, ::Val{fwd}, ::Val{unit}, ::Val{Q}) where {left, fwd, unit, Q}
    Tx = promote_type(eltype(X), eltype(A))
    li, lj, _ = KI.get_local_id()
    gi, gj, _ = KI.get_group_id()
    p, q = left ? (li, lj) : (lj, li)
    r, c = left ? (o + li, (gj - 1) * Q + lj) : ((gi - 1) * Q + li, o + lj)
    inrange = p <= m && (left ? c <= size(X, 2) : r <= size(X, 1))

    x = inrange ? convert(Tx, @inbounds X[r, c]) : zero(Tx)
    # double-buffered, so one barrier per step suffices
    buf = KI.localmemory(Tx, (Q, 2))
    # the element of op(A) coupling this work-item to step k; the steps are serial, so load the
    # next one before the barrier to keep its latency off the critical path
    load(k) = p <= m ? (left ? op_getindex(A, tf, o + p, o + k) : op_getindex(A, tf, o + k, o + p)) :
                       zero(eltype(A))
    a_next = load(fwd ? 1 : m)
    for s in 1:m
        k = fwd ? s : m - s + 1
        b = isodd(s) ? 1 : 2
        a = a_next
        s < m && (a_next = load(fwd ? s + 1 : m - s))
        if p == k
            if !unit
                x = convert(Tx, left ? a \ x : x / a)
            end
            @inbounds buf[q, b] = x
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
        if inrange && (fwd ? p > k : p < k)
            xk = @inbounds buf[q, b]
            x = convert(Tx, left ? x - a * xk : x - xk * a)
        end
    end
    inrange && (@inbounds X[r, c] = x)
    return
end

function trsm_blocks!(X, A, tfun, upper, unit, left)
    n = size(A, 1)
    fwd = left ? !upper : upper
    nrhs = size(X, left ? 2 : 1)
    Q = nrhs == 1 ? 1 : 4
    wg, ng = left ? ((TRSM_BLOCK, Q), (1, cld(nrhs, Q))) : ((Q, TRSM_BLOCK), (cld(nrhs, Q), 1))
    tc = tfun === identity ? 'N' : tfun === transpose ? 'T' : 'C'
    # of the destination's type, which some back-ends require to dispatch to their gemm
    α = -one(eltype(X))
    for s in 1:cld(n, TRSM_BLOCK)
        o, hi = fwd ? ((s - 1) * TRSM_BLOCK, min(s * TRSM_BLOCK, n)) :
                      (max(0, n - s * TRSM_BLOCK), n - (s - 1) * TRSM_BLOCK)
        KI.@launch KI.get_backend(X) workgroupsize=wg numgroups=ng trsm_block_kernel!(
            X, A, tfun, o, hi - o, Val(left), Val(fwd), Val(unit), Val(Q))
        blk, rest = o+1:hi, fwd ? (hi+1:n) : (1:o)
        isempty(rest) && continue
        if left
            Ablk = tfun === identity ? view(A, rest, blk) : view(A, blk, rest)
            if X isa AbstractVector
                LinearAlgebra.mul!(view(X, rest), tc, Ablk, view(X, blk), α, true)
            else
                LinearAlgebra.mul!(view(X, rest, :), tc, 'N', Ablk, view(X, blk, :), α, true)
            end
        else
            Ablk = tfun === identity ? view(A, blk, rest) : view(A, rest, blk)
            LinearAlgebra.mul!(view(X, :, rest), 'N', tc, view(X, :, blk), Ablk, α, true)
        end
    end
    X
end

# C = op(A) \ rhs (left) or rhs / op(A), computed in the promoted element type, so a narrower C
# only rounds the solution, not the right-hand side or the residuals stored between blocks
function trsm!(C, A, rhs, tfun, upper, unit, left)
    A = Base.unalias(C, A)
    Tx = promote_type(eltype(C), eltype(A), eltype(rhs))
    if Tx === eltype(C)
        trsm_blocks!(C === rhs ? C : (C .= rhs), A, tfun, upper, unit, left)
    else
        C .= trsm_blocks!(similar(rhs, Tx) .= rhs, A, tfun, upper, unit, left)
    end
    C
end

function generic_trimatdiv!(C::AnyStridedGPUVecOrMat{R}, uploc, isunitc, tfun::Function, A::AnyStridedGPUMatrix{T}, B::AbstractVecOrMat{S}) where {T,S,R}
    if size(A,2) != size(B,1)
        throw(DimensionMismatch(lazy"matrix A has dimensions $(size(A)), right hand side B has dimensions $(size(B))"))
    end
    if size(C) != size(B)
        throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs $(size(B))"))
    end
    isempty(B) && return C
    upper = tfun === identity ? uploc == 'U' : uploc != 'U'
    trsm!(C, A, B, tfun, upper, isunitc == 'U', true)
end

function generic_mattridiv!(C::AnyStridedGPUMatrix{R}, uploc, isunitc, tfun::Function, A::AbstractMatrix{T}, B::AnyStridedGPUMatrix{S}) where {T,S,R}
    if size(A,2) != size(B,1)
        throw(DimensionMismatch(lazy"left hand side A has dimensions $(size(A)), matrix B has dimensions $(size(B))"))
    end
    if size(C) != size(A)
        throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs $(size(A))"))
    end
    isempty(A) && return C
    upper = tfun === identity ? uploc == 'U' : uploc != 'U'
    trsm!(C, B, A, tfun, upper, isunitc == 'U', false)
end

const AnyGPUOperand = Union{AnyStridedGPUVecOrMat, AdjOrTrans{<:Any,<:AnyStridedGPUVecOrMat}}

# Products and solves with a triangular matrix `A` and another operand `B` (on either side).
# BLAS needs `B` as a matrix that it updates in place (or, for products, writes to `C`), so a
# wrapped `B` is copied into `C` first. Sizes are checked by the generic kernels instead.
tri_blas_operands(C, A, B) =
    Base.allequal(map(eltype, (C, A, B))) && size(C) == size(B) && !isempty(C) &&
    blas_layout(A) && blas_layout(C) && !Base.mightalias(C, A)

# whether `B` can be passed as is, rather than copied into `C`
blas_operand(B, C) = B isa AnyStridedGPUVecOrMat && blas_layout(B) && (B === C || !Base.mightalias(B, C))
operand_copyto!(C, B) = C === B ? C : (C .= B)

function LinearAlgebra.generic_trimatmul!(C::AnyStridedGPUVecOrMat, uploc, isunitc, tfun::Function, A::AnyStridedGPUMatrix, B::AnyGPUOperand)
    if tri_blas_operands(C, A, B) && size(A, 2) == size(B, 1)
        trans = trans_char(tfun)
        if C isa AbstractVector
            return blas_trmv!(uploc, trans, isunitc, A, operand_copyto!(C, B))
        else
            B′ = blas_operand(B, C) ? B : operand_copyto!(C, B)
            return blas_trmm!('L', uploc, trans, isunitc, true, A, B′, C)
        end
    end
    generic_trimatmul!(C, uploc, isunitc, tfun, A, B)
end
function LinearAlgebra.generic_mattrimul!(C::AnyStridedGPUMatrix, uploc, isunitc, tfun::Function, A::AnyGPUOperand, B::AnyStridedGPUMatrix)
    if tri_blas_operands(C, B, A) && size(A, 2) == size(B, 1)
        A′ = blas_operand(A, C) ? A : operand_copyto!(C, A)
        return blas_trmm!('R', uploc, trans_char(tfun), isunitc, true, B, A′, C)
    end
    generic_mattrimul!(C, uploc, isunitc, tfun, A, B)
end
function LinearAlgebra.generic_trimatdiv!(C::AnyStridedGPUVecOrMat, uploc, isunitc, tfun::Function, A::AnyStridedGPUMatrix, B::AnyGPUOperand)
    if tri_blas_operands(C, A, B) && size(A, 2) == size(B, 1)
        trans = trans_char(tfun)
        X = operand_copyto!(C, B)
        if C isa AbstractVector
            return blas_trsv!(uploc, trans, isunitc, A, X)
        else
            return blas_trsm!('L', uploc, trans, isunitc, true, A, X)
        end
    end
    generic_trimatdiv!(C, uploc, isunitc, tfun, A, B)
end
function LinearAlgebra.generic_mattridiv!(C::AnyStridedGPUMatrix, uploc, isunitc, tfun::Function, A::AnyGPUOperand, B::AnyStridedGPUMatrix)
    if tri_blas_operands(C, B, A) && size(A, 2) == size(B, 1)
        return blas_trsm!('R', uploc, trans_char(tfun), isunitc, true, B, operand_copyto!(C, A))
    end
    generic_mattridiv!(C, uploc, isunitc, tfun, A, B)
end

tri_wrapper(uploc, isunitc) = uploc == 'U' ? (isunitc == 'U' ? UnitUpperTriangular : UpperTriangular) :
                                             (isunitc == 'U' ? UnitLowerTriangular : LowerTriangular)

# triangular * triangular, which BLAS can only do after materializing the second factor
function LinearAlgebra.generic_trimatmul!(C::AnyStridedGPUMatrix, uploc, isunitc, tfun::Function, A::AnyStridedGPUMatrix,
                                          B::LinearAlgebra.UpperOrLowerTriangular{<:Any,<:AnyGPUOperand})
    if C isa AbstractGPUMatrix && tri_blas_operands(C, A, B) && size(A, 2) == size(B, 1)
        copyto!(C, B)
        return blas_trmm!('L', uploc, trans_char(tfun), isunitc, true, A, C, C)
    end
    _triangular_matmatmul!(C, tfun(tri_wrapper(uploc, isunitc)(A)), B, true, false)
end

# LinearAlgebra's generic inverse of a triangular matrix uses scalar indexing
for t in (:LowerTriangular, :UnitLowerTriangular, :UpperTriangular, :UnitUpperTriangular)
    @eval function LinearAlgebra.inv(A::$t{T,<:AnyStridedGPUMatrix{T}}) where {T}
        S = typeof(inv(oneunit(T)))
        out = fill!(similar(parent(A), S, size(A)), zero(S))
        view(out, diagind(out)) .= one(S)
        $t(LinearAlgebra.ldiv!(A, out))
    end
end

function generic_rmul!(X::AbstractArray, s::Number)
    @kernel function rmul_kernel!(X, s)
        i = @index(Global, Linear)
        @inbounds X[i] *= s
    end
    rmul_kernel!(get_backend(X))(X, s; ndrange = size(X))
    return X
end

function LinearAlgebra.rmul!(A::AnyStridedGPUArray, b::Number)
    b === true && return A
    # false is a strong zero, which BLAS libraries don't implement
    b === false && return fill!(A, zero(eltype(A)))
    return gpu_scal!(b, A)
end
function gpu_scal!(α, x)
    α′ = blas1_scalar(eltype(x), α)
    if α′ !== nothing && blas_vector_operand(x)
        blas_scal!(α′, x)
    else
        generic_rmul!(x, α)
    end
    return x
end
LinearAlgebra.rmul!(A::Diagonal{T, <:AbstractGPUArray}, b::Number) where {T} = generic_rmul!(A.diag, b)

function generic_lmul!(s::Number, X::AbstractArray)
    @kernel function lmul_kernel!(X, s)
        i = @index(Global, Linear)
        @inbounds X[i] = s*X[i]
    end
    lmul_kernel!(get_backend(X))(X, s; ndrange = size(X))
    return X
end

LinearAlgebra.lmul!(a::Number, B::AbstractGPUArray) = generic_lmul!(a, B)
LinearAlgebra.lmul!(a::Number, B::Diagonal{T, <:AbstractGPUArray}) where {T} = generic_lmul!(a, B.diag)


## permutedims
LinearAlgebra.permutedims!(dest::AbstractGPUArray, src::AbstractGPUArray, perm) =
    permutedims!(dest, src, Tuple(perm))

@inline @generated function permute_linearindex(size::NTuple{N,T}, l::T,
                                                strides::NTuple{N,T}) where {N,T}
    quote
        l -= one(T)
        res = one(T)
        Base.Cartesian.@nexprs $(N-1) i->begin
            assume(size[i] > 0)
            @inbounds l, s = divrem(l, size[i])
            @inbounds res += s * strides[i]
        end
        return @inbounds res + strides[N] * l
    end
end

function LinearAlgebra.permutedims!(dest::AbstractGPUArray,
                                    src::AbstractGPUArray,
                                    perm::NTuple{N}) where N
    if length(dest) <= typemax(UInt32)
        _permutedims!(UInt32, dest, src, perm)
    else
        _permutedims!(UInt64, dest, src, perm)
    end
end

function _permutedims!(::Type{IT}, dest::AbstractGPUArray,
                       src::AbstractGPUArray, perm::NTuple{N}) where {IT,N}
    @assert length(src) <= typemax(IT)
    Base.checkdims_perm(dest, src, perm)
    # not every back-end supports launching an empty kernel (JuliaGPU/Metal.jl#980)
    isempty(dest) && return dest
    dest_strides = ntuple(k->k==1 ? 1 : prod(i->size(dest, i), 1:k-1), N)
    dest_strides_perm = ntuple(i->IT(dest_strides[findfirst(==(i), perm)]), N)
    size_src = IT.(size(src))
    @kernel function permutedims_kernel!(dest, src, size_src, dest_strides_perm)
        SLI = @index(Global, Linear)
        assume(0 < SLI <= typemax(IT))
        LI = IT(SLI)
        dest_index = permute_linearindex(size_src, LI, dest_strides_perm)
        @inbounds dest[dest_index] = src[LI]
    end
    kernel = permutedims_kernel!(get_backend(dest))
    kernel(vec(dest), vec(src), size_src, dest_strides_perm; ndrange = size(dest))
    return dest
end

## norm

LinearAlgebra.norm(v::AnyGPUArray, p::Real=2) =
    p == 2 && blas_vector_operand(v) ? blas_nrm2(v) : generic_norm(v, p)

function LinearAlgebra.norm(D::Diagonal{<:Any,<:AnyGPUVector}, p::Real=2)
    r = norm(D.diag, p)
    # the off-diagonal zeros decide negative norms
    size(D, 1) > 1 && p < 0 && !isnan(r) ? zero(r) : r
end

function generic_norm(v::AbstractArray{T}, p::Real) where {T}
    result_type, sum_type, promote_ = _normtypes(T)
    isempty(v) && return zero(result_type)
    p == 0 && return convert(result_type, count(!iszero, v))
    spp = convert(sum_type, p)
    init = zero(sum_type)  # To set the accumulation type in `sum`
    result = if p > 1 && isfinite(p)
        # Accept the unscaled sum unless it overflowed or underflow may have cost accuracy.
        # A term below floatmin can lose all of its value when subnormals are flushed to
        # zero, so require the sum to dwarf `length(v)` such losses.
        s = _sum_pow(promote_, v, p, spp, init)
        isfinite(s) && s >= length(v) * (floatmin(sum_type) / eps(sum_type)) &&
            return convert(result_type, p == 2 ? sqrt(s) : s^inv(spp))
        # A finite sum below that threshold is below 1, so every component is too. Scaling
        # by 1/eps is then exact and lifts subnormal components (where the back-end keeps
        # them) into the normal range before taking magnitudes, which would otherwise round
        # complex ones to the subnormal grid.
        f = isfinite(s) ? inv(eps(sum_type)) : one(sum_type)
        mag(x) = norm(promote_(x) * f)
        # take the maximum of the same magnitudes that get scaled, so the largest ratio is
        # exactly 1 even for large p. Divide rather than multiply by inv(scale), which
        # overflows for subnormal scales.
        scale = maximum(mag, v)
        if iszero(scale) || isinf(scale)
            return convert(result_type, scale / f)
        end
        s = _sum_pow(x -> mag(x) / scale, v, p, spp, init)
        scale * (p == 2 ? sqrt(s) : s^inv(spp)) / f
    elseif p > 1 || p < -1  # May need rescaling
        # Rescaling heuristic similar to Base, see LinearAlgebra/src/generic.jl
        infnorm = p > 1 ? maximum(norm, v) : minimum(norm, v)
        if isinf(p) || iszero(infnorm) || isinf(infnorm)
            return convert(result_type, infnorm)  # Return early to skip conversions
        end
        factor = convert(sum_type, infnorm)
        if isfinite(length(v) * factor^spp) && !iszero(factor^spp)  # No rescaling
            sum(x -> norm(promote_(x))^spp, v; init=init)^inv(spp)
        else  # Rescaling
            factor * (sum(x -> (norm(promote_(x)) / factor)^spp, v; init=init)^inv(spp))
        end
    elseif p == 1
        sum(x -> norm(promote_(x)), v; init=init)
    else
        sum(x -> norm(promote_(x))^spp, v; init=init)^inv(spp)
    end
    return convert(result_type, result)
end

# sum(norm(f(x))^p), branching on p outside the kernel
function _sum_pow(f, v, p, spp, init)
    if p == 2
        return sum(x -> LinearAlgebra.norm_sqr(f(x)), v; init=init)
    else
        return sum(x -> norm(f(x))^spp, v; init=init)
    end
end

function _normtypes(::Type{T}) where {T}
    result_type = typeof(float(norm(zero(T))))
    # Accumulate in at least Float32, like nrm2 in CUBLAS
    sum_type = promote_type(Float32, result_type)
    # If sum_type is wider than T, promote before applying other functions. To work in GPU
    # kernels this operation must close around a value, not a type, hence the prototype
    prototype = zero(promote_type(T, sum_type))
    promote_(x) = convert(typeof(prototype), x)
    return result_type, sum_type, promote_
end

## normalize
@static if VERSION < v"1.14.0-DEV.2264" # no longer needed as of JuliaLang/LinearAlgebra#1634
# Avoid `first(a)` scalar indexing in LinearAlgebra.normalize (JuliaGPU/CUDA.jl#3097)
function LinearAlgebra.normalize(a::AnyGPUArray, p::Real=2)
    nrm = norm(a, p)
    if !isempty(a)
        T = typeof(zero(eltype(a))/nrm)
        aa = LinearAlgebra.copymutable_oftype(a, T)
        return LinearAlgebra.__normalize!(aa, nrm)
    else
        T = typeof(zero(eltype(a))/nrm)
        return T[]
    end
end
end
## opnorm

function LinearAlgebra.opnorm1(A::AnyGPUArray{T,2}) where {T}
    result_type, sum_type, promote_ = _normtypes(T)
    result = maximum(sum(x -> norm(promote_(x)), A; dims=1); init=zero(sum_type))
    return convert(result_type, result)
end

function LinearAlgebra.opnormInf(A::AnyGPUArray{T,2}) where {T}
    result_type, sum_type, promote_ = _normtypes(T)
    result = maximum(sum(x -> norm(promote_(x)), A; dims=2); init=zero(sum_type))
    return convert(result_type, result)
end

## symmetric

# prevent scalar indexing (upstream? this version is slower than a simple loop)
function Base.similar(A::Hermitian{<:Any,<:AbstractGPUArray}, ::Type{T}) where T
    B = similar(parent(A), T)
    fill!(view(B, diagind(B)), 0)
    return Hermitian(B, ifelse(A.uplo == 'U', :U, :L))
end

# LinearAlgebra's method for strided destinations (Julia 1.12+) is ambiguous with GPUArrays'
# copy between GPU arrays, and writes the diagonal element by element
for W in (:Symmetric, :Hermitian)
    @eval function Base.copyto!(A::AnyStridedGPUMatrix, B::$W{<:Any,<:AnyStridedGPUMatrix})
        axes(A) == axes(B) || return copyto_reshaped!(A, B)
        return structured_copyto!(A, $W(Base.unalias(A, parent(B)), LinearAlgebra.sym_uplo(B.uplo)))
    end
end

## rotate

function LinearAlgebra.rotate!(x::AnyStridedGPUArray, y::AnyStridedGPUArray, c::Number, s::Number)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"rotate arguments have lengths $(length(x)) and $(length(y))"))
    # false is a strong zero, which BLAS libraries don't implement
    T = eltype(x)
    c′, s′ = blas_scalar(real(T), c), blas1_scalar(T, s)
    if c isa Bool || s isa Bool || !(c′ isa real(T)) || s′ === nothing || !blas_vector_operands(x, y)
        generic_rotate!(x, y, c, s)
    else
        blas_rot!(x, y, c′, s′)
    end
    return x, y
end

function generic_rotate!(x, y, c, s)
    @kernel function rotate_kernel!(x, y, c, s)
        i = @index(Global, Linear)
        @inbounds xi = x[i]
        @inbounds yi = y[i]
        @inbounds x[i] = s*yi +      c *xi
        @inbounds y[i] = c*yi - conj(s)*xi
    end
    rotate_kernel!(get_backend(x))(x, y, c, s; ndrange = size(x))
    return x, y
end

## reflect

function LinearAlgebra.reflect!(x::AnyStridedGPUArray, y::AnyStridedGPUArray, c::Number, s::Number)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"reflect arguments have lengths $(length(x)) and $(length(y))"))
    @kernel function reflect_kernel!(x, y, c, s)
        i = @index(Global, Linear)
        @inbounds xi = x[i]
        @inbounds yi = y[i]
        @inbounds x[i] =      c  * xi + s * yi
        @inbounds y[i] = conj(s) * xi - c * yi
    end
    reflect_kernel!(get_backend(x))(x, y, c, s; ndrange = size(x))
    return x, y
end

## dot

function gpu_dot(x, y)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"dot product arguments have lengths $(length(x)) and $(length(y))"))
    isempty(x) && return dot(zero(eltype(x)), zero(eltype(y)))
    blas_vector_inputs(x, y) ? blas_dot(x, y) : generic_dot(x, y)
end
generic_dot(x, y) = mapreduce(dot, +, x, y)

function gpu_dotu(x, y)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"dot product arguments have lengths $(length(x)) and $(length(y))"))
    isempty(x) && return zero(eltype(x)) * zero(eltype(y))
    blas_vector_inputs(x, y) ? blas_dotu(x, y) : generic_dotu(x, y)
end
generic_dotu(x, y) = mapreduce(*, +, x, y)

# LinearAlgebra's fallback, which most wrappers of GPU arrays end up in, indexes them element
# by element
LinearAlgebra.dot(x::AnyGPUArray, y::AnyGPUArray) = wrapped_dot(x, y)
wrapped_dot(x, y) = gpu_dot(x, y)
# keep LinearAlgebra's algorithms for structured matrices
wrapped_dot(x::Transpose, y::Transpose) = dot(parent(x), parent(y))
wrapped_dot(x::Diagonal, y::Diagonal) = dot(x.diag, y.diag)
function wrapped_dot(x::Diagonal, y::AbstractMatrix)
    size(x) == size(y) ||
        throw(DimensionMismatch(lazy"Diagonal has size $(size(x)) but matrix has size $(size(y))"))
    isempty(x) && return dot(zero(eltype(x)), zero(eltype(y)))
    mapreduce(identity, +, Broadcast.broadcasted((d, i, y) -> dot(d, y[i, i]), x.diag, axes(y, 1), Ref(y)))
end
wrapped_dot(x::AbstractMatrix, y::Diagonal) = conj(wrapped_dot(y, x))

# these take precedence over released back-ends' own methods for some strided arrays, which
# don't handle all of them (e.g. AMDGPU 2.13 and two-dimensional views)
LinearAlgebra.dot(x::AbstractGPUArray, y::AbstractGPUArray) = gpu_dot(x, y)
LinearAlgebra.dot(x::SubArray{<:Any,<:Any,<:AbstractGPUArray,<:Any,false}, y::SubArray{<:Any,<:Any,<:AbstractGPUArray,<:Any,false}) =
    gpu_dot(x, y)
LinearAlgebra.dot(x::PermutedDimsArray{<:Any,<:Any,<:Any,<:Any,<:AbstractGPUArray}, y::PermutedDimsArray{<:Any,<:Any,<:Any,<:Any,<:AbstractGPUArray}) =
    gpu_dot(x, y)

# LinearAlgebra methods that are ambiguous with the `AnyGPUArray` one: for strided arrays of
# BLAS eltypes, which it would pass to the host BLAS library, ...
for T in (Float32, Float64, ComplexF32, ComplexF64)
    S = typeintersect(LinearAlgebra.StridedVecLike{T}, AnyGPUArray{T})
    @eval LinearAlgebra.dot(x::$S, y::$S) = gpu_dot(x, y)
end
# ... for adjoints, ...
LinearAlgebra.dot(x::Adjoint{<:Union{Real,Complex},<:AnyGPUArray}, y::Adjoint{<:Union{Real,Complex},<:AnyGPUArray}) =
    conj(dot(parent(x), parent(y)))
# ... and for Hermitian matrices, whose dot product is real (and, with Julia 1.11 and later,
# of a real type)
function LinearAlgebra.dot(x::Hermitian{<:Union{Real,Complex},<:AnyGPUArray}, y::Hermitian{<:Union{Real,Complex},<:AnyGPUArray})
    size(x) == size(y) ||
        throw(DimensionMismatch(lazy"A has dimensions $(size(x)) but B has dimensions $(size(y))"))
    T = typeof(dot(zero(eltype(x)), zero(eltype(y))))
    r = isempty(x) ? zero(real(T)) : mapreduce((a, b) -> real(dot(a, b)), +, x, y)
    @static VERSION >= v"1.11" ? r : (T <: Complex ? T(r) : r)
end

# LinearAlgebra sends `dot` of other strided arrays with BLAS eltypes, e.g. views, to its BLAS
# wrappers, which would take host pointers. Back-ends' own `dot` methods still take precedence.
for (T, f, g) in ((:Float32, :dot, :gpu_dot), (:Float64, :dot, :gpu_dot),
                  (:ComplexF32, :dotc, :gpu_dot), (:ComplexF64, :dotc, :gpu_dot),
                  (:ComplexF32, :dotu, :gpu_dotu), (:ComplexF64, :dotu, :gpu_dotu))
    @eval LinearAlgebra.BLAS.$f(x::AnyStridedGPUArray{$T}, y::AnyStridedGPUArray{$T}) = $g(x, y)
end

Base.:(*)(x::Transpose{<:Any,<:AnyStridedGPUVector{T}}, y::AnyStridedGPUVector{T}) where {T<:Complex} =
    gpu_dotu(parent(x), y)

function LinearAlgebra.BLAS.asum(x::AnyStridedGPUArray{<:LinearAlgebra.BlasFloat})
    isempty(x) && return zero(real(eltype(x)))
    blas_vector_operand(x) ? blas_asum(x) : generic_asum(x)
end
generic_asum(x) = mapreduce(z -> abs(real(z)) + abs(imag(z)), +, x)

## axp{b}y

function LinearAlgebra.axpby!(α::Number, x::AnyStridedGPUArray, β::Number, y::AnyStridedGPUArray)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"axpby arguments have lengths $(length(x)) and $(length(y))"))
    # false is a strong zero, which BLAS libraries don't implement
    if α === false
        β === false ? fill!(y, zero(eltype(y))) : β === true || gpu_scal!(β, y)
    elseif β === false
        x′, y′ = blas1_pair(x, y)
        y′ .= x′ .* α
    elseif β === true
        gpu_axpy!(α, x, y)
    else
        T = eltype(y)
        α′, β′ = blas1_scalar(T, α), blas1_scalar(T, β)
        if α′ !== nothing && β′ !== nothing && blas_vector_operands(x, y)
            blas_axpby!(α′, x, β′, y)
        else
            generic_axpby!(α, x, β, y)
        end
    end
    return y
end
function generic_axpby!(α, x, β, y)
    x′, y′ = blas1_pair(x, y)
    y′ .= x′ .* α .+ y′ .* β
    return y
end
# like BLAS, pair the elements of operands that only have the same length
blas1_pair(x, y) = axes(x) == axes(y) ? (x, y) : (vec(x), vec(y))

function LinearAlgebra.axpy!(α::Number, x::AnyStridedGPUArray, y::AnyStridedGPUArray)
    length(x) == length(y) ||
        throw(DimensionMismatch(lazy"axpy arguments have lengths $(length(x)) and $(length(y))"))
    α === false || gpu_axpy!(α, x, y)
    return y
end
function gpu_axpy!(α, x, y)
    α′ = blas1_scalar(eltype(y), α)
    α′ !== nothing && blas_vector_operands(x, y) ? blas_axpy!(α′, x, y) : generic_axpy!(α, x, y)
end
function generic_axpy!(α, x, y)
    x′, y′ = blas1_pair(x, y)
    y′ .+= x′ .* α
    return y
end

## matrix addition

function gpu_geam(op, A, B)
    size(A) == size(B) ||
        throw(DimensionMismatch(lazy"dimensions must match: a has dims $(axes(A)), b has dims $(axes(B))"))
    T = eltype(A)
    pA, pB = LinearAlgebra._unwrap(A), LinearAlgebra._unwrap(B)
    # BLAS computes in the eltype of the operands, which e.g. for Bool isn't that of the result
    if eltype(B) == T && Base.promote_op(op, T, T) == T && !isempty(A) &&
       blas_layout(pA) && blas_layout(pB)
        tA, tB = Char(LinearAlgebra.wrapper_char(A)), Char(LinearAlgebra.wrapper_char(B))
        # a real -1 avoids the cross terms of complex multiplication
        β = op === (+) ? true : -one(real(T))
        return blas_geam!(tA, tB, true, pA, β, pB, similar(pA, T, size(A)))
    end
    broadcast(op, A, B)
end
for op in (:+, :-)
    @eval begin
        Base.$op(A::AnyStridedGPUMatrix, B::AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}) = gpu_geam($op, A, B)
        Base.$op(A::AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}, B::AnyStridedGPUMatrix) = gpu_geam($op, A, B)
        Base.$op(A::AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}, B::AdjOrTrans{<:Any,<:AnyStridedGPUMatrix}) = gpu_geam($op, A, B)
    end
end

## Givens rotations

# BLAS rotations take a real cosine, which `givens` stores in the eltype of the sine
givens_rotate!(x, y, c, s) = isreal(c) ? rotate!(x, y, real(c), s) : generic_rotate!(x, y, c, s)

function LinearAlgebra.lmul!(G::LinearAlgebra.Givens, A::AnyStridedGPUVecOrMat)
    G.i2 > size(A, 1) && throw(DimensionMismatch("column indices for rotation are outside the matrix"))
    givens_rotate!(view(A, G.i1, :), view(A, G.i2, :), G.c, G.s)
    return A
end

function LinearAlgebra.rmul!(A::AnyStridedGPUMatrix, G::LinearAlgebra.Givens)
    G.i2 > size(A, 2) && throw(DimensionMismatch("column indices for rotation are outside the matrix"))
    givens_rotate!(view(A, :, G.i1), view(A, :, G.i2), G.c, -conj(G.s))
    return A
end

## QR factorization

# GPU arrays are strided, so LinearAlgebra factors them, and multiplies by the `Q` of their
# factorization, with LAPACK, which needs host pointers. The methods here call
# `LAPACK.geqrf!` and `LAPACK.ormqr!` instead, which back-ends with a vendor library
# implement for their arrays, and implement these for other arrays, and the QR of other
# eltypes, with Householder reflections packed as by LinearAlgebra's generic QR: a few array
# operations per reflection, with its scalars computed on the host. (`Q` and `R` can differ
# in sign from LAPACK's where a column needs no reflection, as LinearAlgebra's generic ones
# do.)

const GPUQRPackedQ = QRPackedQ{<:Any,<:AnyStridedGPUMatrix}
const GPUQRQ = Union{GPUQRPackedQ,AdjointQ{<:Any,<:GPUQRPackedQ}}

# LinearAlgebra's `reflector!` of the vector `[α; x]`, where `α` is the element of the
# one-element view `a`: overwrites `α` with `β` and `x` with the tail of the Householder vector,
# whose first element is an implicit one, and returns `τ`
function gpu_reflector!(a, x)
    ξ1 = @allowscalar a[1]
    normu = hypot(abs(ξ1), norm(x))
    iszero(normu) && return zero(ξ1 / normu)
    ν = typeof(ξ1)(copysign(normu, real(ξ1)))
    ξ1 += ν
    @allowscalar a[1] = -ν
    x ./= ξ1
    return ξ1 / ν
end

# the Householder vector stored in column `k` of a packed factorization, with its implicit one
function householder_vector(factors, k)
    v = factors[k:end, k]
    @allowscalar v[1] = one(eltype(v))
    return v
end

# B = (I - τ v v') B, and A = A (I - τ v v')
function reflect_left!(B, v, τ)
    w = B' * v                      # (v' B)', a scalar for a vector `B`
    B .-= v .* (τ .* w')
    return B
end
function reflect_right!(A, v, τ)
    w = A * v
    A .-= (w .* τ) .* v'
    return A
end

# LAPACK's geqrf: overwrites `A` with `R` and, below its diagonal, the Householder vectors
function generic_geqrf!(A::AbstractMatrix{T}, τ::AbstractVector{T}) where {T}
    m, n = size(A)
    length(τ) == min(m, n) || throw(DimensionMismatch(lazy"tau has length $(length(τ)), but needs length $(min(m, n))"))
    τh = zeros(T, min(m, n))
    # (as in LinearAlgebra, complex matrices also reflect their last diagonal entry, to make it
    # real)
    for k in 1:min(m - 1 + !(T <: Real), n)
        τh[k] = gpu_reflector!(view(A, k:k, k), view(A, k+1:m, k))
        if k < n && !iszero(τh[k])
            reflect_left!(view(A, k:m, k+1:n), householder_vector(A, k), conj(τh[k]))
        end
    end
    copyto!(τ, τh)
    return A, τ
end

# LAPACK's ormqr: `C = op(Q) C` (`side == 'L'`) or `C op(Q)` (`side == 'R'`), where `op` is the
# identity (`trans == 'N'`) or the adjoint, and `Q = H_1 ⋯ H_k` has the Householder vectors of
# its reflections `H_i = I - τ_i v_i v_i'` stored in `A`
function generic_ormqr!(side::AbstractChar, trans::AbstractChar, A::AbstractMatrix,
                        τ::AbstractVector, C::AbstractVecOrMat)
    side in ('L', 'R') || throw(ArgumentError(lazy"side argument must be 'L' (left) or 'R' (right), got '$side'"))
    trans in ('N', 'T', 'C') || throw(ArgumentError(lazy"trans argument must be 'N' (no transpose), 'T' (transpose), or 'C' (conjugate transpose), got '$trans'"))
    eltype(A) <: Complex && trans == 'T' && throw(ArgumentError("trans argument 'T' is not supported for a complex Q, use 'C'"))
    m = size(A, 1)
    k = length(τ)
    k <= min(m, size(A, 2)) || throw(DimensionMismatch(lazy"invalid number of reflectors: k = $k should be <= $(min(m, size(A, 2)))"))
    if side == 'L'
        size(C, 1) == m || throw(DimensionMismatch(lazy"for a left-sided multiplication, the first dimension of C, $(size(C, 1)), must equal the first dimension of A, $m"))
    else
        size(C, 2) == m || throw(DimensionMismatch(lazy"for a right-sided multiplication, the second dimension of C, $(size(C, 2)), must equal the first dimension of A, $m"))
    end

    adj = trans != 'N'
    τh = Array(τ)
    # Q C applies H_k first, Q' C applies H_1 first, and the other way around from the right
    order = (side == 'L') == adj ? (1:k) : (k:-1:1)
    for i in order
        τi = adj ? conj(τh[i]) : τh[i]
        iszero(τi) && continue
        if side == 'L'
            reflect_left!(C isa AbstractVector ? view(C, i:m) : view(C, i:m, :),
                          householder_vector(A, i), τi)
        elseif C isa AbstractVector
            # a column, so `Q` is `1×1`: the reflection of the one-element `v_1 = [1]`
            C .*= one(eltype(C)) - τi
        else
            reflect_right!(view(C, :, i:m), householder_vector(A, i), τi)
        end
    end
    return C
end

# (`τ` can be a host vector, e.g. after LinearAlgebra converts the eltype of a factorization)
for T in (:Float32, :Float64, :ComplexF32, :ComplexF64)
    @eval begin
        LinearAlgebra.LAPACK.geqrf!(A::AnyStridedGPUMatrix{$T}, τ::AbstractVector{$T}) =
            generic_geqrf!(A, τ)
        LinearAlgebra.LAPACK.ormqr!(side::AbstractChar, trans::AbstractChar,
                                    A::AnyStridedGPUMatrix{$T}, τ::AbstractVector{$T},
                                    C::AnyStridedGPUVecOrMat{$T}) =
            generic_ormqr!(side, trans, A, τ, C)
    end
end

# Vendor libraries address matrices by a leading dimension and vectors as contiguous, but the
# back-ends' methods also accept views that these can't represent (e.g. with a step in the
# rows), and empty arrays, which some libraries reject: only call `LAPACK` with others.
lapack_operands(xs...) = all(x -> !isempty(x) && blas_matrix_layout(x), xs)

LinearAlgebra.qr!(A::AnyStridedGPUMatrix, ::NoPivot) =
    QR(generic_geqrf!(A, similar(A, min(size(A)...)))...)
# (LinearAlgebra's method for BLAS eltypes calls LAPACK's geqrt, for the compact WY form, which
# back-ends don't implement, with the block size)
LinearAlgebra.qr!(A::AnyStridedGPUMatrix{<:BlasFloat}, ::NoPivot; blocksize=nothing) =
    lapack_operands(A) ? QR(LAPACK.geqrf!(A)...) : QR(generic_geqrf!(A, similar(A, min(size(A)...)))...)

qr_ormqr!(side, trans, A, τ, C) =
    lapack_operands(A, τ, C) ? LAPACK.ormqr!(side, trans, A, τ, C) :
                               generic_ormqr!(side, trans, A, τ, C)

LinearAlgebra.lmul!(Q::GPUQRPackedQ, B::AnyStridedGPUVecOrMat) =
    generic_ormqr!('L', 'N', Q.factors, Q.τ, B)
LinearAlgebra.lmul!(Q::AdjointQ{<:Any,<:GPUQRPackedQ}, B::AnyStridedGPUVecOrMat) =
    generic_ormqr!('L', 'C', Q.Q.factors, Q.Q.τ, B)
LinearAlgebra.rmul!(A::AnyStridedGPUVecOrMat, Q::GPUQRPackedQ) =
    generic_ormqr!('R', 'N', Q.factors, Q.τ, A)
LinearAlgebra.rmul!(A::AnyStridedGPUVecOrMat, Q::AdjointQ{<:Any,<:GPUQRPackedQ}) =
    generic_ormqr!('R', 'C', Q.Q.factors, Q.Q.τ, A)
# ... and for BLAS eltypes, for which the above are ambiguous with LinearAlgebra's methods, with
# the same eltype bounds as those (so that back-ends' methods stay more specific)
LinearAlgebra.lmul!(Q::QRPackedQ{T,<:AnyStridedGPUMatrix}, B::AnyStridedGPUVecOrMat{T}) where {T<:BlasFloat} =
    qr_ormqr!('L', 'N', Q.factors, Q.τ, B)
LinearAlgebra.rmul!(A::AnyStridedGPUVecOrMat{T}, Q::QRPackedQ{T,<:AnyStridedGPUMatrix}) where {T<:BlasFloat} =
    qr_ormqr!('R', 'N', Q.factors, Q.τ, A)
for (S, trans) in ((:BlasReal, 'T'), (:BlasComplex, 'C'))
    @eval begin
        LinearAlgebra.lmul!(Q::AdjointQ{<:Any,<:QRPackedQ{T,<:AnyStridedGPUMatrix}}, B::AnyStridedGPUVecOrMat{T}) where {T<:$S} =
            qr_ormqr!('L', $trans, Q.Q.factors, Q.Q.τ, B)
        LinearAlgebra.rmul!(A::AnyStridedGPUVecOrMat{T}, Q::AdjointQ{<:Any,<:QRPackedQ{T,<:AnyStridedGPUMatrix}}) where {T<:$S} =
            qr_ormqr!('R', $trans, Q.Q.factors, Q.Q.τ, A)
    end
end

# LinearAlgebra applies `Q` to an identity matrix on the host to materialize it: `Q * I`,
# `I * Q` and `copy(Q)` are the square `Q`, `Matrix(Q)` and `AT(Q)` the compact one with
# `min(m, n)` columns
function gpu_identity(Q::GPUQRQ, J::UniformScaling)
    T = promote_type(eltype(Q), eltype(J))
    factors = Q isa AdjointQ ? Q.Q.factors : Q.factors
    return copyto!(similar(factors, T, size(Q)), J)
end
Base.:(*)(Q::GPUQRQ, J::UniformScaling) =
    lmul!(convert(AbstractQ{promote_type(eltype(Q), eltype(J))}, Q), gpu_identity(Q, J))
Base.:(*)(J::UniformScaling, Q::GPUQRQ) =
    rmul!(gpu_identity(Q, J), convert(AbstractQ{promote_type(eltype(Q), eltype(J))}, Q))
# (before Julia 1.13, LinearAlgebra implements these in terms of scaling by a number)
Base.:(*)(Q::GPUQRQ, b::Number) = Q * (b * I)
Base.:(*)(a::Number, Q::GPUQRQ) = (a * I) * Q
Base.copymutable(Q::GPUQRQ) = Q * I
function compact_q(Q::QRPackedQ)
    m, n = size(Q.factors)
    lmul!(Q, copyto!(similar(Q.factors, eltype(Q), m, min(m, n)), I))
end
Base.Matrix{T}(Q::QRPackedQ{S,<:AnyStridedGPUMatrix}) where {T,S} = Matrix{T}(Array(compact_q(Q)))
# (also what LinearAlgebra's `convert(AT, Q)` calls; typed on any `AbstractQ` so that the
# back-ends' constructors for their arrays stay more specific)
(::Type{AT})(Q::AbstractQ) where {AT<:AbstractGPUArray} = AT(gpu_matrix(Q))
gpu_matrix(Q::AbstractQ) = Matrix(Q)
gpu_matrix(Q::GPUQRPackedQ) = compact_q(Q)

# `F \ B` pads the right-hand side to the solution's size (for wide problems) in a host array,
# or, since JuliaLang/LinearAlgebra.jl#1746, in one like it if it is strided
@static if hasmethod(LinearAlgebra._zeros, Tuple{Type{Float32},Vector{Float32},Factorization})
    for AT in (:AnyGPUArray, :AnyStridedGPUArray)
        @eval LinearAlgebra._zeros(::Type{T}, B::Union{$AT{<:Any,1},$AT{<:Any,2}}, F::Factorization) where {T} =
            fill!(similar(B, T, LinearAlgebra._ret_size(F, B)), zero(T))
    end
else
    LinearAlgebra._zeros(::Type{T}, b::AnyGPUVector, n::Integer) where {T} =
        fill!(similar(b, T, max(length(b), n)), zero(T))
    LinearAlgebra._zeros(::Type{T}, B::AnyGPUMatrix, n::Integer) where {T} =
        fill!(similar(B, T, max(size(B, 1), n), size(B, 2)), zero(T))
end

# LinearAlgebra's minimum-norm solution of a wide problem, which indexes element by element:
# reflections on the rows of `R` (from the right) reduce it to a triangle, whose solution they
# then map back
function LinearAlgebra._wide_qr_ldiv!(F::QR{T,<:AnyStridedGPUMatrix}, B::AnyStridedGPUMatrix{T}) where {T}
    m, n = size(F)
    lmul!(F.Q', view(B, 1:m, :))
    R = F.R
    τ = zeros(T, m)
    for k in m:-1:1
        # reflect row `k` within columns `k` and `m+1:n`, and the rows above it with it
        x = view(R, k, m+1:n)
        τ[k] = gpu_reflector!(view(R, k:k, k), x)
        if k > 1
            w = view(R, 1:k-1, k) .+ view(R, 1:k-1, m+1:n) * conj.(x)
            w .*= τ[k]
            view(R, 1:k-1, k) .-= w
            view(R, 1:k-1, m+1:n) .-= w .* transpose(x)
        end
    end
    ldiv!(UpperTriangular(view(R, :, 1:m)), view(B, 1:m, :))
    view(B, m+1:size(B, 1), :) .= zero(T)
    for k in 1:m
        s = view(B, k, :) .+ transpose(view(B, m+1:n, :)) * view(R, k, m+1:n)
        s .*= τ[k]
        view(B, k, :) .-= s
        view(B, m+1:n, :) .-= conj.(view(R, k, m+1:n)) .* transpose(s)
    end
    return B
end

## identity and zero equality check

Base.iszero(x::AbstractGPUMatrix{T}) where {T} = all(iszero, x)
function Base.isone(x::AbstractGPUMatrix{T}) where {T}
    n,m = size(x)
    m != n && return false

    # lazily perform `x-I`
    bc = Broadcast.broadcasted(x, CartesianIndices(x)) do _x, inds
        _x - (inds[1] == inds[2] ? one(_x) : zero(_x))
    end
    # reduce the Broadcasted object directly
    _ak_mapreduce(iszero, &, Broadcast.instantiate(bc); backend=get_backend(x), init=true)
end

## Kronecker product

@kernel function kron_kernel_vec!(z, @Const(x), @Const(y))
    i, j = @index(Global, NTuple)

    @inbounds z[(i - 1) * length(y) + j] = x[i] * y[j]
end

function LinearAlgebra.kron!(z::AbstractGPUVector{T1}, x::AbstractGPUVector{T2}, y::AbstractGPUVector{T3}) where {T1,T2,T3}
    @assert length(z) == length(x) * length(y)

    backend = KernelAbstractions.get_backend(z)
    kernel = kron_kernel_vec!(backend)

    kernel(z, x, y, ndrange=(length(x), length(y)))

    return z
end

function LinearAlgebra.kron(x::AbstractGPUVector{T1}, y::AbstractGPUVector{T2}) where {T1,T2}
    T = promote_type(T1, T2)
    z = similar(x, T, length(x) * length(y))
    return kron!(z, x, y)
end

@kernel function kron_kernel!(C, @Const(A), @Const(B))
    ai, aj = @index(Global, NTuple)  # Indices in the result matrix

    # lb1, lb2 = size(B)  # Dimensions of B
    lb1 = size(B, 1)
    lb2 = size(B, 2)

    # Map global indices (ai, aj) to submatrices of the Kronecker product
    i_a = fld1(ai, lb1)  # Corresponding row index in A
    i_b = mod1(ai, lb1)  # Corresponding row index in B
    j_a = fld1(aj, lb2)  # Corresponding col index in A
    j_b = mod1(aj, lb2)  # Corresponding col index in B

    @inbounds C[ai, aj] = A[i_a, j_a] * B[i_b, j_b]
end

trans_adj_wrappers = (
    T -> :(AbstractGPUVecOrMat{$T}),
    T -> :(Transpose{$T, <:AbstractGPUVecOrMat{$T}}),
    T -> :(Adjoint{$T, <:AbstractGPUVecOrMat{$T}}),
)

for wrapa in trans_adj_wrappers, wrapb in trans_adj_wrappers
    TypeA = wrapa(:T1)
    TypeB = wrapb(:T2)
    TypeC = :(AbstractGPUVecOrMat{T3})

    @eval function LinearAlgebra.kron!(C::$TypeC, A::$TypeA, B::$TypeB) where {T1, T2, T3}
        @assert size(C, 1) == size(A, 1) * size(B, 1)
        @assert size(C, 2) == size(A, 2) * size(B, 2)

        backend = KernelAbstractions.get_backend(C)
        kernel = kron_kernel!(backend)

        kernel(C, A, B, ndrange=(size(C, 1), size(C, 2)))

        return C
    end

    @eval function LinearAlgebra.kron(A::$TypeA, B::$TypeB) where {T1, T2}
        T = promote_type(T1, T2)
        C = similar(A, T, size(A, 1) * size(B, 1), size(A, 2) * size(B, 2))
        return kron!(C, A, B)
    end
end

const GPUVecOrMatOrAdjTrans = Union{
    AbstractGPUVecOrMat,
    Transpose{<:Any, <:AbstractGPUVecOrMat},
    Adjoint{<:Any, <:AbstractGPUVecOrMat},
}

# the diagonal can be a GPU vector, or any isbits vector (e.g., a range or FillArrays' `Ones`)
@kernel function kron_diag_dense_kernel!(C, @Const(a), @Const(B))
    ci, cj = @index(Global, NTuple)
    i, bi = fldmod1(ci, size(B, 1))
    j, bj = fldmod1(cj, size(B, 2))
    @inbounds C[ci, cj] = i == j ? a[i] * B[bi, bj] : zero(eltype(C))
end

@kernel function kron_dense_diag_kernel!(C, @Const(A), @Const(b))
    ci, cj = @index(Global, NTuple)
    i, bi = fldmod1(ci, length(b))
    j, bj = fldmod1(cj, length(b))
    @inbounds C[ci, cj] = bi == bj ? A[i, j] * b[bi] : zero(eltype(C))
end

function _check_kron_size(C, A, B)
    sz = (size(A, 1) * size(B, 1), size(A, 2) * size(B, 2))
    size(C) == sz || throw(DimensionMismatch("output has size $(size(C)), expected $sz"))
    return nothing
end

_similar_kron(X, A, B) =
    similar(X, promote_type(eltype(A), eltype(B)), size(A, 1) * size(B, 1), size(A, 2) * size(B, 2))

function LinearAlgebra.kron!(C::AbstractGPUMatrix, A::Diagonal, B::GPUVecOrMatOrAdjTrans)
    _check_kron_size(C, A, B)
    kron_diag_dense_kernel!(get_backend(C))(C, A.diag, B; ndrange = size(C))
    return C
end

function LinearAlgebra.kron!(C::AbstractGPUMatrix, A::GPUVecOrMatOrAdjTrans, B::Diagonal)
    _check_kron_size(C, A, B)
    kron_dense_diag_kernel!(get_backend(C))(C, A, B.diag; ndrange = size(C))
    return C
end

LinearAlgebra.kron(A::Diagonal, B::GPUVecOrMatOrAdjTrans) = kron!(_similar_kron(B, A, B), A, B)
LinearAlgebra.kron(A::GPUVecOrMatOrAdjTrans, B::Diagonal) = kron!(_similar_kron(A, A, B), A, B)

function LinearAlgebra.kron!(C::Diagonal{<:Any, <:AbstractGPUVector}, A::Diagonal{T1, <:AbstractGPUVector}, B::Diagonal{T2, <:AbstractGPUVector}) where {T1, T2}
    kron!(C.diag, A.diag, B.diag)
    return C
end

function LinearAlgebra.kron(A::Diagonal{T1, <:AbstractGPUVector}, B::Diagonal{T2, <:AbstractGPUVector}) where {T1, T2}
    Diagonal(kron(A.diag, B.diag))
end
