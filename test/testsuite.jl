# test suite that can be used for all packages inheriting from GPUArrays
#
# use this by either calling `test`, or inspecting the dictionary `tests`

module TestSuite

export supported_eltypes

using GPUArrays

using KernelAbstractions
using LinearAlgebra
using JLD2
using Random
using Test

using Adapt

test_result(@nospecialize(a), @nospecialize(b); kwargs...) = a == b
test_result(::Nothing, ::Nothing; kwargs...) = true
test_result(::Nothing, @nospecialize(b); kwargs...) = false
test_result(@nospecialize(a), ::Nothing; kwargs...) = false
test_result(a::Number, b::Number; kwargs...) = ≈(a, b; kwargs...)
test_result(a::Missing, b::Missing; kwargs...) = true
test_result(a::Number, b::Missing; kwargs...) = false
test_result(a::Missing, b::Number; kwargs...) = false
# Branch on eltype at runtime so one compiled method body handles every
# (T, ndims) combination — the `where T` version would still instantiate
# per element type even under @nospecialize.
function test_result(@nospecialize(a::AbstractArray), @nospecialize(b::AbstractArray); kwargs...)
    T = eltype(a)
    # The original `where T<:…` methods required matching eltypes; preserve
    # that by falling through to `a == b` when they diverge.
    if eltype(b) === T
        if T <: Number
            return ≈(collect(a), collect(b); kwargs...)
        elseif T <: NTuple{N,<:Number} where {N}
            ET = eltype(T)
            return ≈(reinterpret(ET, collect(a)), reinterpret(ET, collect(b)); kwargs...)
        end
    end
    a == b
end
function test_result(@nospecialize(as::Tuple), @nospecialize(bs::Tuple); kwargs...)
    length(as) == length(bs) || return false
    all(zip(as, bs)) do (a, b)
        test_result(a, b; kwargs...)
    end
end

function compare(@nospecialize(f), AT::Type{<:AbstractGPUArray}, @nospecialize(xs...); kwargs...)
    # copy on the CPU, adapt on the GPU, but keep Ref's
    cpu_in = map(x -> isa(x, Base.RefValue) ? x[] : deepcopy(x), xs)
    gpu_in = map(x -> isa(x, Base.RefValue) ? x[] : adapt(AT, x), xs)

    cpu_out = f(cpu_in...)
    gpu_out = f(gpu_in...)

    test_result(cpu_out, gpu_out; kwargs...)
end

function compare(@nospecialize(f), AT::Type{<:Array}, @nospecialize(xs...); kwargs...)
    # no need to actually run this tests: we have nothing to compare against,
    # and we'll run it on a CPU array anyhow when comparing to a GPU array.
    #
    # this method exists so that we can at least run the test suite with Array,
    # and make sure we cover other tests (that don't call `compare`) too.
    return true
end

# Base's exact result, for rules that `compare`'s approximate comparison does not check: the
# value (with `isequal`, so signed zeros count) and type of a scalar, the element type, size and
# values of an array (or of each array of a tuple), or the type of the error Base throws
function exact_result(@nospecialize(f), @nospecialize(xs...))
    r = try
        f(xs...)
    catch err
        return typeof(err)
    end
    return exact(r)
end
exact(x::AbstractArray) = (eltype(x), size(x), collect(x))
exact(x::Tuple) = map(exact, x)
exact(x) = (typeof(x), x)
compare_exact(@nospecialize(f), AT::Type{<:AbstractGPUArray}, @nospecialize(xs...)) =
    isequal(exact_result(f, map(deepcopy, xs)...),
            exact_result(f, map(x -> x isa AbstractArray ? adapt(AT, x) : x, xs)...))
compare_exact(@nospecialize(f), AT::Type{<:Array}, @nospecialize(xs...)) = true

# element types that are supported by the array type
supported_eltypes(AT, test) = supported_eltypes(AT)
supported_eltypes(AT) = supported_eltypes()
supported_eltypes() = (Int16, Int32, Int64,
                       @static(VERSION >= v"1.12" ? (Int128,) : ())...,
                       Float16, Float32, Float64,
                       ComplexF16, ComplexF32, ComplexF64,
                       Complex{Int16}, Complex{Int32}, Complex{Int64})

# The element types for tests of code that only depends on the kind of element type: `eltypes`
# without the integer, real and complex types of other widths than Int32, Float16 and Float32
# (except for those in `keep`), which take the same code paths. Every element type compiles
# its own kernels, which dominates the test time on GPUs. Types that a back-end adds are kept,
# and all of `eltypes` are if none of them would be.
const redundant_eltypes = (Int16, Int64, Int128, Float64,
                           ComplexF16, ComplexF64, Complex{Int16}, Complex{Int64})
function representative_eltypes(eltypes; keep=())
    typs = filter(T -> T in keep || !(T in redundant_eltypes), eltypes)
    return isempty(typs) ? eltypes : typs
end

# derived sparse container types that are supported by the array type
sparse_types(::Type{AT}) where {AT} = ()

# some convenience predicates for filtering test eltypes
isrealtype(T) = T <: Real
iscomplextype(T) = T <: Complex
isrealfloattype(T) = T <: AbstractFloat
isfloattype(T) = T <: AbstractFloat || T <: Complex{<:AbstractFloat}
NaN_T(T::Type{<:AbstractFloat}) = T(NaN)
NaN_T(T::Type{<:Complex{<:AbstractFloat}}) = T(NaN, NaN)

# list of tests
const tests = Dict()
macro testsuite(name, ex)
    safe_name = lowercase(replace(replace(name, " "=>"_"), "/"=>"_"))
    fn = Symbol("test_$(safe_name)")
    quote
        # the supported element types can be overrided by passing in a different set,
        # or by specializing the `supported_eltypes` function on the array type and test.
        $(esc(fn))(AT; eltypes=supported_eltypes(AT, $(esc(fn)))) = $(esc(ex))(AT, eltypes)

        @assert !haskey(tests, $name)
        tests[$name] = $fn
    end
end

include("testsuite/construction.jl")
include("testsuite/indexing.jl")
include("testsuite/base.jl")
include("testsuite/aliasing.jl")
include("testsuite/vector.jl")
include("testsuite/reductions.jl")
include("testsuite/sorting.jl")
include("testsuite/set.jl")
include("testsuite/accumulate.jl")
include("testsuite/findall.jl")
include("testsuite/broadcasting.jl")
include("testsuite/linalg.jl")
include("testsuite/math.jl")
include("testsuite/random.jl")
include("testsuite/uniformscaling.jl")
include("testsuite/statistics.jl")
include("testsuite/sparse.jl")
include("testsuite/alloc_cache.jl")
include("testsuite/jld2ext.jl")
include("testsuite/unions.jl")

"""
Runs the entire GPUArrays test suite on array type `AT`
"""
function test(AT::Type)
    for (name, fun) in tests
        code = quote
            $fun($AT)
        end
        @eval @testset $name $code
    end
end

end
