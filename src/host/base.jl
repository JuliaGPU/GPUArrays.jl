# common Base functionality
import Base: _RepeatInnerOuter

@kernel function issorted_kernel!(
        data,
        violations,
        ord,
    )
    i = @index(Global)
    if i <= length(violations)
        @inbounds begin
            a = data[i]
            b = data[i + 1]
            violations[i] = Base.Order.lt(ord, b, a)
        end
    end
end

function Base.issorted(A::AbstractGPUArray; lt::Function = isless, by::Function = identity, rev::Bool = false, order = Base.Order.Forward)
    if order === Base.Order.Reverse
        rev = !rev
        order = Base.Order.Forward
    elseif order !== Base.Order.Forward
        throw(ArgumentError("custom orderings are not supported on GPU"))
    end

    n = length(A)
    n ≤ 1 && return true

    ord = Base.Order.ord(lt, by, rev, order)

    violations = similar(A, Bool, n - 1)
    backend = get_backend(A)

    issorted_kernel!(backend)(
        A,
        violations,
        ord,
        ndrange = n - 1,
    )

    return !any(Array(violations))
end

# Handle `out = repeat(x; inner)` by parallelizing over `out` array This can benchmark
# faster if repeating elements along the first axis (i.e. `inner=(n, ones...)`), as data
# access can be contiguous on write.
@kernel function repeat_inner_dst_kernel!(
    xs::AbstractArray{<:Any, N},
    inner::NTuple{N, Int},
    out::AbstractArray{<:Any, N}
) where {N}
    # Get the "stride" index in each dimension, where the size
    # of the stride is given by `inner`. The stride-index (sdx) then
    # corresponds to the index of the repeated value in `xs`.
    odx = @index(Global, Cartesian)
    dest_inds = odx.I
    sdx = ntuple(N) do i
        @inbounds (dest_inds[i] - 1) ÷ inner[i] + 1
    end
    @inbounds out[odx] = xs[CartesianIndex(sdx)]
end

# Handle `out = repeat(x; inner)` by parallelizing over the `xs` array This tends to
# benchmark faster by having fewer read operations and avoiding the costly division
# operation. Additionally, when repeating over the trailing dimension. `inner=(ones..., n)`,
# data access can be contiguous during both the read and write operations.
@kernel function repeat_inner_src_kernel!(
    xs::AbstractArray{<:Any, N},
    inner::NTuple{N, Int},
    out::AbstractArray{<:Any, N}
) where {N}
    # Get single element from src
    idx = @index(Global, Cartesian)
    @inbounds val = xs[idx]

    # Loop over "repeat" indices of inner
    for rdx in CartesianIndices(inner)
        # Get destination CartesianIndex
        odx = ntuple(N) do i
            @inbounds (idx[i]-1) * inner[i] + rdx[i]
        end
        @inbounds out[CartesianIndex(odx)] = val
    end
end

function repeat_inner(xs::AnyGPUArray, inner)
    out = similar(xs, eltype(xs), inner .* size(xs))
    any(==(0), size(out)) && return out # consistent with `Base.repeat`

    # Pick which kernel to launch based on `inner`, using the heuristic that if the largest
    # entry in `inner` is `inner[1]`, then we should parallelize over `out`. Otherwise, we
    # should parallelize over `xs`. This choice is purely for performance. Better heuristics
    # may exist, but hopefully, this is good enough.
    #
    # Using `repeat_inner_src_kernel!`, requires fewer read ops (`prod(size(xs))` vs.
    # `prod(size(out))`) and generally benchmarks faster than `repeat_inner_dst_kernel!`.
    # However, for `inner = (n, 1, 1)`, `repeat_inner_dst_kernel!` benchmarked faster as it
    # avoids strided memory access over `out`.
    # See https://github.com/JuliaGPU/GPUArrays.jl/pull/400#issuecomment-1172641982 for the
    # relevant benchmarks.
    if argmax(inner) == firstindex(inner)
        # Parallelize over the destination array
        kernel = repeat_inner_dst_kernel!(get_backend(out))
        kernel(xs, inner, out; ndrange=size(out))
    else
        # Parallelize over the source array
        kernel = repeat_inner_src_kernel!(get_backend(xs))
        kernel(xs, inner, out; ndrange=size(xs))
    end
    return out
end

@kernel function repeat_outer_kernel!(
    xs::AbstractArray{<:Any, N},
    xssize::NTuple{N},
    outer::NTuple{N},
    out::AbstractArray{<:Any, N}
) where {N}
    # Get index to input element
    idx = @index(Global, Cartesian)
    @inbounds val = xs[idx]

    # Loop over repeat indices, copying val to out
    for rdx in CartesianIndices(outer)
        # Get destination CartesianIndex
        odx = ntuple(N) do i
            @inbounds idx[i] + xssize[i] * (rdx[i] -1)
        end
        @inbounds out[CartesianIndex(odx)] = val
    end
end

function repeat_outer(xs::AnyGPUArray, outer)
    out = similar(xs, eltype(xs), outer .* size(xs))
    any(==(0), size(out)) && return out # consistent with `Base.repeat`
    kernel = repeat_outer_kernel!(get_backend(xs))
    kernel(xs, size(xs), outer, out; ndrange=size(xs))
    return out
end

# Overload methods used by `Base.repeat`.
# No need to implement `repeat_inner_outer` since this is implemented in `Base` as
# `repeat_outer(repeat_inner(arr, inner), outer)`.
function _RepeatInnerOuter.repeat_inner(xs::AnyGPUArray{<:Any, N}, dims::NTuple{N}) where {N}
    return repeat_inner(xs, dims)
end

function _RepeatInnerOuter.repeat_outer(xs::AnyGPUArray{<:Any, N}, dims::NTuple{N}) where {N}
    return repeat_outer(xs, dims)
end

function _RepeatInnerOuter.repeat_outer(xs::AnyGPUArray{<:Any, 1}, dims::Tuple{Any})
    return repeat_outer(xs, dims)
end

function _RepeatInnerOuter.repeat_outer(xs::AnyGPUArray{<:Any, 2}, dims::NTuple{2, Any})
    return repeat_outer(xs, dims)
end


## PermutedDimsArrays

using Base: PermutedDimsArrays

# PermutedDimsArrays' custom copyto! doesn't know how to deal with GPU arrays
function PermutedDimsArrays._copy!(dest::PermutedDimsArray{T,N,<:Any,<:Any,<:AbstractGPUArray}, src) where {T,N}
    dest .= src
    dest
end


## concatenation

# hacky overloads to make simple vcat and hcat with numbers work as expected.
# we can't really make this work in general without Base providing
# a dispatch mechanism for output container type.
#
# Like Base, a leading scalar in `vcat` or `hcat` is one element along the first dimension
# and along the dimension being concatenated, and stretches along every other dimension.
@inline Base.vcat(a::Number, b::AbstractGPUArray) =
    vcat(fill!(similar(b, typeof(a), (1,size(b)[2:end]...)), a), b)
@inline Base.hcat(a::Number, b::AbstractGPUArray) =
    hcat(fill!(similar(b, typeof(a), (1, 1, size(b)[3:end]...)), a), b)

# Base fills the result of `[a;; b]` one element at a time, and since Julia 1.12 also that of
# `[a b; c d]`, so build them from `hcat`, `vcat` and `cat` instead. Blocks are converted to
# the common element type first, as concatenating in stages would otherwise round values
# that only the final element type can hold.
function Base.hvcat(rows::Tuple{Vararg{Int}}, a::AnyGPUArray, as::AnyGPUArray...)
    as = (a, as...)
    sum(rows) == length(as) || throw(DimensionMismatch(
        "expected $(sum(rows)) blocks for rows $rows, got $(length(as))"))
    T = promote_type(map(eltype, as)...)
    as = map(x -> convert(AbstractArray{T}, x), as)
    offsets = cumsum((0, rows...))
    return vcat((hcat(as[(offsets[i] + 1):offsets[i + 1]]...) for i in eachindex(rows))...)
end

Base.hvncat(dim::Int, a::AnyGPUArray, as::AnyGPUArray...) = cat(a, as...; dims = dim)

# `dims` counts the blocks along each dimension. With `row_first`, they're given row by row,
# so the runs of consecutive blocks are rows to be concatenated along the second dimension.
function Base.hvncat(dims::Tuple{Vararg{Int}}, row_first::Bool, a::AnyGPUArray,
                     as::AnyGPUArray...)
    as = (a, as...)
    prod(dims) == length(as) || throw(DimensionMismatch(
        "expected $(prod(dims)) blocks for shape $dims, got $(length(as))"))
    T = promote_type(map(eltype, as)...)
    blocks = [convert(AbstractArray{T}, x) for x in as]
    order = row_first && length(dims) > 1 ? (2, 1, 3:length(dims)...) : 1:length(dims)
    for d in order
        n = dims[d]
        blocks = [cat(blocks[i:(i + n - 1)]...; dims = d) for i in 1:n:length(blocks)]
    end
    return only(blocks)
end


## reshape

function Base.reshape(a::AbstractGPUArray{T,M}, dims::NTuple{N,Int}) where {T,N,M}
  if prod(dims) != length(a)
      throw(DimensionMismatch("new dimensions $(dims) must be consistent with array size $(size(a))"))
  end

  if N == M && dims == size(a)
      return a
  end

  derive(T, a, dims, 0)
end


## stack

# Julia 1.14 copies each slice of `stack(...; dims)` element by element when `dims` isn't
# the trailing dimension (JuliaLang/julia#64622), so copy each slice with a single `copyto!`
# into the slice of the output, like Julia 1.13 does
@static if isdefined(Base, :_dim_stack_slice!)
    function Base._dim_stack!(dims::Int, B::AbstractGPUArray, x1, xrest)
        ax1 = Base._iterator_axes(x1)
        i = firstindex(B, dims)
        copyto!(selectdim(B, dims, i), x1)
        for x in xrest
            Base._stack_size_check(x, ax1)
            i += 1
            copyto!(selectdim(B, dims, i), x)
        end
        return nothing
    end
end


## reinterpret

function Base.reinterpret(::Type{T}, a::AbstractGPUArray{S,N}) where {T,S,N}
  err = _reinterpret_exception(T, a)
  err === nothing || throw(err)

  if sizeof(T) == sizeof(S) # for N == 0
    osize = size(a)
  else
    isize = size(a)
    size1 = div(isize[1]*sizeof(S), sizeof(T))
    osize = tuple(size1, Base.tail(isize)...)
  end

  return derive(T, a, osize, 0)
end

function _reinterpret_exception(::Type{T}, a::AbstractArray{S,N}) where {T,S,N}
  if !isbitstype(T) || !isbitstype(S)
    return ReinterpretBitsTypeError{T,typeof(a)}()
  end
  if N == 0 && sizeof(T) != sizeof(S)
    return ReinterpretZeroDimError{T,typeof(a)}()
  end
  if N != 0 && sizeof(S) != sizeof(T)
      ax1 = axes(a)[1]
      dim = length(ax1)
      if Base.rem(dim*sizeof(S),sizeof(T)) != 0
        return ReinterpretDivisibilityError{T,typeof(a)}(dim)
      end
      if first(ax1) != 1
        return ReinterpretFirstIndexError{T,typeof(a),typeof(ax1)}(ax1)
      end
  end
  return nothing
end

struct ReinterpretBitsTypeError{T,A} <: Exception end
function Base.showerror(io::IO, ::ReinterpretBitsTypeError{T, <:AbstractArray{S}}) where {T, S}
  print(io, "cannot reinterpret an `$(S)` array to `$(T)`, because not all types are bitstypes")
end

struct ReinterpretZeroDimError{T,A} <: Exception end
function Base.showerror(io::IO, ::ReinterpretZeroDimError{T, <:AbstractArray{S,N}}) where {T, S, N}
  print(io, "cannot reinterpret a zero-dimensional `$(S)` array to `$(T)` which is of a different size")
end

struct ReinterpretDivisibilityError{T,A} <: Exception
  dim::Int
end
function Base.showerror(io::IO, err::ReinterpretDivisibilityError{T, <:AbstractArray{S,N}}) where {T, S, N}
  dim = err.dim
  print(io, """
      cannot reinterpret an `$(S)` array to `$(T)` whose first dimension has size `$(dim)`.
      The resulting array would have non-integral first dimension.
      """)
end

struct ReinterpretFirstIndexError{T,A,Ax1} <: Exception
  ax1::Ax1
end
function Base.showerror(io::IO, err::ReinterpretFirstIndexError{T, <:AbstractArray{S,N}}) where {T, S, N}
  ax1 = err.ax1
  print(io, "cannot reinterpret a `$(S)` array to `$(T)` when the first axis is $ax1. Try reshaping first.")
end


## reinterpret(reshape)

function Base.reinterpret(::typeof(reshape), ::Type{T}, a::AbstractGPUArray) where {T}
  osize = _base_check_reshape_reinterpret(T, a)
  return derive(T, a, osize, 0)
end

# taken from reinterpretarray.jl
# TODO: move these Base definitions out of the ReinterpretArray struct for reuse
function _base_check_reshape_reinterpret(::Type{T}, a::AbstractGPUArray{S}) where {T,S}
  isbitstype(T) || throwbits(S, T, T)
  isbitstype(S) || throwbits(S, T, S)
  if sizeof(S) == sizeof(T)
      N = ndims(a)
      size(a)
  elseif sizeof(S) > sizeof(T)
      d, r = divrem(sizeof(S), sizeof(T))
      r == 0 || throwintmult(S, T)
      N = ndims(a) + 1
      (d, size(a)...)
  else
      d, r = divrem(sizeof(T), sizeof(S))
      r == 0 || throwintmult(S, T)
      N = ndims(a) - 1
      N > -1 || throwsize0(S, T, "larger")
      axes(a, 1) == Base.OneTo(sizeof(T) ÷ sizeof(S)) || throwsize1(a, T)
      size(a)[2:end]
  end
end

@noinline function throwbits(S::Type, T::Type, U::Type)
  throw(ArgumentError("cannot reinterpret `$(S)` as `$(T)`, type `$(U)` is not a bits type"))
end

@noinline function throwintmult(S::Type, T::Type)
  throw(ArgumentError("`reinterpret(reshape, T, a)` requires that one of `sizeof(T)` (got $(sizeof(T))) and `sizeof(eltype(a))` (got $(sizeof(S))) be an integer multiple of the other"))
end

@noinline function throwsize0(S::Type, T::Type, msg)
  throw(ArgumentError("cannot reinterpret a zero-dimensional `$(S)` array to `$(T)` which is of a $msg size"))
end

@noinline function throwsize1(a::AbstractArray, T::Type)
    throw(ArgumentError("`reinterpret(reshape, $T, a)` where `eltype(a)` is $(eltype(a)) requires that `axes(a, 1)` (got $(axes(a, 1))) be equal to 1:$(sizeof(T) ÷ sizeof(eltype(a))) (from the ratio of element sizes)"))
end


## views

struct Contiguous end
struct MaybeContiguous end
struct NonContiguous end

# NOTE: this covers more cases than the I<:... in Base.FastContiguousSubArray
GPUIndexStyle() = Contiguous()
GPUIndexStyle(I...) = NonContiguous()
GPUIndexStyle(::Union{Base.ScalarIndex, CartesianIndex}...) = Contiguous()
GPUIndexStyle(::Colon, ::Union{Base.ScalarIndex, CartesianIndex}...) = Contiguous()
GPUIndexStyle(::Base.Slice, ::Union{Base.ScalarIndex, CartesianIndex}...) = Contiguous()
GPUIndexStyle(::AbstractUnitRange, ::Union{Base.ScalarIndex, CartesianIndex}...) = Contiguous()
GPUIndexStyle(::Colon, I...) = GPUIndexStyle(I...)
GPUIndexStyle(::Base.Slice, I...) = GPUIndexStyle(I...)
# Two or more adjacent AbstractUnitRange indices can't be classified statically;
# whether the view is contiguous depends on the lengths of the ranges (e.g.
# `view(A, 1:1, 1:1)` is contiguous, but `view(A, 1:2, 1:2)` is not). Defer
# those cases to a runtime stride check.
GPUIndexStyle(::AbstractUnitRange, ::AbstractUnitRange,
              ::Vararg{Union{AbstractUnitRange, Base.ScalarIndex, CartesianIndex}}) =
    MaybeContiguous()
# Disambiguate the above from the recursive `Base.Slice` rule: a leading Slice
# covers a full dimension and should be stripped, regardless of what follows.
GPUIndexStyle(::Base.Slice, i2::AbstractUnitRange,
              I::Vararg{Union{AbstractUnitRange, Base.ScalarIndex, CartesianIndex}}) =
    GPUIndexStyle(i2, I...)

viewlength() = ()
@inline viewlength(::Real, I...) = viewlength(I...) # skip scalar

@inline viewlength(i1::AbstractUnitRange, I...) = (Base.length(i1), viewlength(I...)...)
@inline viewlength(i1::AbstractUnitRange, ::Base.ScalarIndex...) = (Base.length(i1),)

# adaptor to upload an array to the GPU
struct ToGPU{A<:AbstractGPUArray}
    array::A
end
ToGPU(A::WrappedArray) = ToGPU(parent(A))
# these wrappers have no `parent`, so `parent(A) === A`
ToGPU(A::Bidiagonal) = ToGPU(A.dv)
ToGPU(A::Tridiagonal) = ToGPU(A.d)
ToGPU(A::Base.LogicalIndex) = ToGPU(A.mask)
function Adapt.adapt_storage(to::ToGPU, xs::Union{Array,BitArray})
    arr = similar(to.array, eltype(xs), size(xs))
    copyto!(arr, xs)
    arr
end

@inline function Base.view(A::AbstractGPUArray, I::Vararg{Any,N}) where {N}
    J = to_indices(A, I)
    J_gpu = map(j->adapt(ToGPU(A), j), J)
    @boundscheck checkbounds(A, J...)
    unsafe_view(A, J_gpu, GPUIndexStyle(I...))
end

# A view of a non-contiguous view stays a `SubArray`, so the method above does not apply
# and the index arrays are never uploaded. Let Base compose the indices, which it does on
# the host, and upload the composed ones.
@inline function Base.view(A::WrappedGPUArray, I::Vararg{Any,N}) where {N}
    V = invoke(Base.view, Tuple{AbstractArray, Vararg{Any,N}}, A, I...)
    V isa SubArray || return V
    P = parent(V)
    I_composed = parentindices(V)
    J = map(j->adapt(ToGPU(P), j), I_composed)
    J === I_composed ? V : SubArray(P, J)
end

@inline function unsafe_view(A, I, ::Contiguous)
    unsafe_contiguous_view(Base._maybe_reshape_parent(A, Base.index_ndims(I...)), I, viewlength(I...))
end
@inline function unsafe_contiguous_view(a::AbstractGPUArray{T}, I::NTuple{N,Base.ViewIndex}, dims::NTuple{M,Integer}) where {T,N,M}
    offset = Base.compute_offset1(a, 1, I)

    derive(T, a, dims, offset)
end

@inline function unsafe_view(A, I, ::NonContiguous)
    Base.unsafe_view(Base._maybe_reshape_parent(A, Base.index_ndims(I...)), I...)
end

@inline function unsafe_view(A, I, ::MaybeContiguous)
    P = Base._maybe_reshape_parent(A, Base.index_ndims(I...))
    if iscontiguous_indices(P, I)
        unsafe_contiguous_view(P, I, viewlength(I...))
    else
        Base.unsafe_view(P, I...)
    end
end

# Determine at runtime whether the view `I` into `A` covers a contiguous
# stretch of memory. Length-1 range indices (and scalars) don't affect the
# traversal stride; each longer range index must sit at the expected parent
# stride and advances it by its length.
@inline iscontiguous_indices(A, I::Tuple) = _iscontiguous_indices(strides(A), I, 1, 1)
@inline _iscontiguous_indices(::Tuple, ::Tuple{}, dim::Int, expected::Int) = true
@inline function _iscontiguous_indices(st::Tuple, I::Tuple, dim::Int, expected::Int)
    idx = I[1]
    rest = Base.tail(I)
    if idx isa AbstractUnitRange
        len = Base.length(idx)
        if len == 1
            _iscontiguous_indices(st, rest, dim+1, expected)
        else
            @inbounds st[dim] == expected || return false
            @inbounds _iscontiguous_indices(st, rest, dim+1, st[dim] * len)
        end
    elseif idx isa CartesianIndex
        _iscontiguous_indices(st, rest, dim+length(idx), expected)
    else # Base.ScalarIndex
        _iscontiguous_indices(st, rest, dim+1, expected)
    end
end
