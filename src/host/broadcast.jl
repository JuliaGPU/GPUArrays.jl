# broadcasting operations

using Base.Broadcast

using Base.Broadcast: BroadcastStyle, Broadcasted, AbstractArrayStyle, instantiate

# split `ComposedFunction` so the kernel closure doesn't hit its kwarg-accepting
# call, whose kwsorter dispatch GPUCompiler can't resolve statically.
@inline Broadcast.broadcasted(S::AbstractGPUArrayStyle, c::ComposedFunction, args...) =
    Broadcast.broadcasted(S, c.outer, Broadcast.broadcasted(S, c.inner, args...))

# but make sure we don't dispatch to the optimized copy method that directly indexes
function Broadcast.copy(bc::Broadcasted{<:AbstractGPUArrayStyle{0}})
    ElType = Broadcast.combine_eltypes(bc.f, bc.args)
    if ElType == Union{}
        # using a Union{} eltype would fail early, during GPU array construction,
        # so use Nothing instead to give the error a chance to be thrown dynamically.
        ElType = Nothing
    end
    dest = copyto!(similar(bc, ElType), bc)
    return @allowscalar dest[CartesianIndex()]  # 0D broadcast needs to unwrap results
end

# we need to override the outer copy method to make sure we never fall back to scalar
# iteration (see, e.g., CUDA.jl#145)
@inline function Broadcast.copy(bc::Broadcasted{<:AbstractGPUArrayStyle})
    ElType = Broadcast.combine_eltypes(bc.f, bc.args)
    if ElType == Union{} || !Base.allocatedinline(ElType)
        # a Union{} or non-isbits eltype would fail early, during GPU array construction,
        # so use a special marker to give the error a chance to be thrown during compilation
        # or even dynamically, and pick that marker up afterwards to throw an error.
        ElType = BrokenBroadcast{ElType}
    end
    copyto!(similar(bc, ElType), bc)
end

struct BrokenBroadcast{T} end
Base.convert(::Type{BrokenBroadcast{T}}, x) where T = BrokenBroadcast{T}()
Base.convert(::Type{BrokenBroadcast{T}}, x::BrokenBroadcast{T}) where T = x
Base.eltype(::Type{BrokenBroadcast{T}}) where T = T

@inline function Base.materialize!(::Style, dest, bc::Broadcasted) where {Style<:AbstractGPUArrayStyle}
    return _copyto!(dest, instantiate(Broadcasted{Style}(bc.f, bc.args, axes(dest))))
end

@inline Base.copyto!(dest::AnyGPUArray, bc::Broadcasted{Nothing}) =
    _copyto!(dest, bc) # Keep it for ArrayConflict

@inline Base.copyto!(dest::AbstractArray, bc::Broadcasted{<:AbstractGPUArrayStyle}) =
    _copyto!(dest, bc)

@inline function _copyto!(dest::AbstractArray, bc::Broadcasted)
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    isempty(dest) && return dest
    if eltype(dest) <: BrokenBroadcast
        throw(ArgumentError("Broadcast operation resulting in $(eltype(eltype(dest))) is not GPU compatible"))
    end
    # (resolves aliasing by object identity, so this has to happen before flattening)
    bc = Broadcast.preprocess(dest, bc)
    if ndims(dest) > 1 && dest isa AbstractGPUArray && can_flatten(bc, axes(dest))
        dest_flat = vec(dest)
        _launch_broadcast!(dest_flat, flatten(bc, axes(dest_flat)))
    else
        _launch_broadcast!(dest, bc)
    end
    return dest
end

# When every array in a broadcast is dense and has the axes of the destination, elements can
# be paired up by linear index, which saves computing a Cartesian index for each of them.
@inline can_flatten(bc::Broadcasted, ax) = can_flatten_args(bc.args, ax)
@inline can_flatten(x::Broadcast.Extruded, ax) = can_flatten(x.x, ax)
@inline can_flatten(x::AbstractGPUArray, ax) = ndims(x) == 0 || axes(x) == ax
@inline can_flatten(x::Union{Number, Ref}, ax) = true
@inline can_flatten(x, ax) = false
@inline can_flatten_args(::Tuple{}, ax) = true
@inline can_flatten_args(args::Tuple, ax) =
    can_flatten(first(args), ax) && can_flatten_args(Base.tail(args), ax)

@inline flatten(bc::Broadcasted{Style}, ax) where {Style} =
    Broadcasted{Style}(bc.f, map(arg -> flatten(arg, ax), bc.args), ax)
@inline flatten(x::Broadcast.Extruded, ax) = flatten(x.x, ax)
@inline flatten(x::AbstractGPUArray, ax) = ndims(x) == 0 ? x : vec(x)
@inline flatten(x, ax) = x

@inline function _launch_broadcast!(dest::AbstractArray, bc::Broadcasted)
    @kernel function broadcast_kernel_linear(dest, bc)
        I = @index(Global, Linear)
        @inbounds dest[I] = bc[I]
    end

    @kernel function broadcast_kernel_cartesian(dest, bc)
        I = @index(Global, Cartesian)
        @inbounds dest[I] = bc[I]
    end

    broadcast_kernel = if ndims(dest) == 1 ||
                          (isa(IndexStyle(dest), IndexLinear) &&
                           isa(IndexStyle(bc), IndexLinear))
        broadcast_kernel_linear(get_backend(dest))
    else
        broadcast_kernel_cartesian(get_backend(dest))
    end

    # ndims check for 0D support
    broadcast_kernel(dest, bc; ndrange = ndims(dest) > 0 ? size(dest) : (1,))
    return dest
end


## map

allequal(x) = true
allequal(x, y, z...) = x == y && allequal(y, z...)

# Ranges are included so `map(f, gpu, 1:n)` stays on the GPU (#580).
function Base.map(f::F, x1::AnyGPUArray, xrest::Vararg{Union{AnyGPUArray, AbstractRange},N}) where {F,N}
    xs = (x1, xrest...)
    same_size = allequal(size.(xs)...)
    # `broadcast` avoids linear indexing of wrapped arrays, which can be slow, and preserves
    # some of the wrappers. for 0-d arrays, it takes the element type from the result.
    wrapped = !(xs isa Tuple{Vararg{Union{AbstractGPUArray, AbstractRange}}})
    if same_size && (N == 0 || ndims(x1) == 0 || wrapped)
        return Broadcast.broadcast_preserving_zero_d(f, xs...)
    end

    ElType = Broadcast.combine_eltypes(f, xs)
    if ElType == Union{} || !Base.allocatedinline(ElType)
        # see `broadcast`
        ElType = BrokenBroadcast{ElType}
    end

    if same_size
        # allocate what `broadcast` would, preserving the shape
        dest = similar(Broadcast.broadcasted(tuple, xs...), ElType)
    else
        # follow Base, which iterates the inputs together like `zip` does: multi-dimensional
        # inputs of the same dimensionality must have the same size, and otherwise the inputs
        # are traversed in memory order up to the shortest one, producing a vector.
        zs = zip(xs...)
        if Base.IteratorSize(zs) isa Base.HasShape
            axes(zs)    # throws the same DimensionMismatch as Base
        end
        dest = similar(first(xs), ElType, minimum(length, xs))
    end

    # sizes aren't known statically, so both cases get compiled for every function. with a
    # vector as the destination, they normally launch the same kernel.
    map!(f, vec(dest), xs...)
    return dest
end

# the i-th element in memory order; linear indices need not start at 1
@inline nth_element(x, i) = @inbounds x[firstindex(x) + i - 1]

# `map!` passes its function to the kernel, which only takes `isbits` values. That excludes
# types like `Complex`, and compositions with a type, which store it in a field.
kernel_callable(f) = f
kernel_callable(::Type{T}) where {T} = (xs...) -> T(xs...)
function kernel_callable(f::ComposedFunction)
    outer, inner = kernel_callable(f.outer), kernel_callable(f.inner)
    return (xs...) -> outer(inner(xs...))
end

function Base.map!(f::F, dest::AnyGPUArray, x::AbstractArray, xs::Vararg{AbstractArray,N}) where {F,N}
    # like Base, pair up elements in memory order regardless of the containers' shapes,
    # stopping at the shortest one (destination included)
    common_length = minimum(length, (dest, x, xs...))
    common_length==0 && return dest
    if eltype(dest) <: BrokenBroadcast
        throw(ArgumentError("Map operation resulting in $(eltype(eltype(dest))) is not GPU compatible"))
    end

    srcs = map(src -> Broadcast.broadcast_unalias(dest, src), (x, xs...))

    @kernel function map_kernel(f, dest, srcs)
        i = @index(Global, Linear)
        # keep `f` itself out of `@inbounds`
        val = f(map(src -> nth_element(src, i), srcs)...)
        @inbounds dest[firstindex(dest) + i - 1] = val
    end

    kernel = map_kernel(get_backend(dest))
    config = KernelAbstractions.launch_config(kernel, common_length, nothing)
    kernel(kernel_callable(f), dest, srcs; ndrange = config[1], workgroupsize = config[2])

    return dest
end
