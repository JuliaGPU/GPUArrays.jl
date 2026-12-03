using ParallelTestRunner: runtests, parse_args
using Test
import GPUArrays

include("testsuite.jl")

const init_worker_code = quote
    using Test, JLArrays, SparseArrays

    include("testsuite.jl")

    TestSuite.sparse_types(::Type{<:JLArray}) = (JLSparseVector, JLSparseMatrixCSC, JLSparseMatrixCSR)
    TestSuite.sparse_types(::Type{<:Array})   = (SparseVector, SparseMatrixCSC)

    # JLArray kernels run on POCL, whose SPIR-V back-end lacks 128-bit integers
    TestSuite.supported_eltypes(::Type{<:JLArray}) =
        filter(!=(Int128), TestSuite.supported_eltypes())
end

const init_code = quote
    using Test, JLArrays, SparseArrays

    import ..TestSuite
end

args = parse_args(ARGS)

testsuite = Dict{String, Expr}()
for AT in (:JLArray, :Array), name in keys(TestSuite.tests)
    testsuite["$(AT)/$name"] = :(TestSuite.tests[$name]($AT))
end

testsuite["JLArray/kernelabstractions"] = quote
    import KernelAbstractions
    import KernelAbstractions as KA
    using JLArrays.JLKernels

    include(joinpath(dirname(pathof(KernelAbstractions)), "..", "test", "testsuite.jl"))

    # JLArrays don't convert dense arrays to sparse ones, and the other two tests only run
    # kernels on KernelAbstractions' own CPU back end
    skip_tests = Set(["sparse", "CPU synchronization", "fallback test: callable types"])
    # JLArray kernels are compiled by POCL, like the CPU back end's, so check them the same way
    Testsuite.testsuite(JLBackend, "CPU", KernelAbstractions.POCL, JLArray,
                        KernelAbstractions.POCL.CLDeviceArray; skip_tests)
end

testsuite["JLArray/kernelinterface"] = quote
    import KernelInterface
    import KernelInterface as KI
    using JLArrays.JLKernels
    import Adapt

    include(joinpath(dirname(pathof(KernelInterface)), "..", "test", "testsuite.jl"))

    Testsuite.testsuite(JLBackend(), JLArray)
end

# captured variables that get boxed (`Core.Box`) lose their type
if isdefined(Test, :detect_closure_boxes)
    testsuite["closure boxes"] = quote
        import GPUArrays
        @test Test.detect_closure_boxes(GPUArrays, GPUArrays.GPUArraysCore, JLArrays) == []
    end
end

# BLAS 1 calls that released back-ends' own methods take and get wrong; these move to the test
# suite once back-ends rely on GPUArrays' methods
testsuite["JLArray/blas1"] = quote
    using LinearAlgebra
    import ..TestSuite: compare
    @testset "dot, $T" for T in (Float32, ComplexF32, Float16, Int64)
        @test_throws DimensionMismatch dot(Diagonal(JLArray(rand(T, 4))), JLArray(rand(T, 16, 1)))
        A, B = rand(T, 4, 6), rand(T, 4, 6)
        @test compare((A, B) -> dot(A', B'), JLArray, A, B)
        x, y = rand(T, 12), rand(T, 12)
        @test compare((x, y) -> dot(view(x, 1:2:12), view(y, 1:2:12)), JLArray, x, y)
        @test compare((A, x) -> dot(A, x[1:12]), JLArray, A[:, 1:3], x)
        @test compare(x -> (r = Base.ReshapedArray(x, (3, 4), ()); dot(r, r)), JLArray, x)

        S, R = rand(T, 4, 4), rand(T, 4, 4)
        @test compare((S, R) -> dot(Hermitian(S), Hermitian(R, :L)), JLArray, S, R)
        # the dot product of Hermitian matrices is real, also in type with Julia 1.11 and later
        H(S) = Hermitian(JLArray(S))
        @test typeof(dot(H(S), H(R))) == typeof(dot(Hermitian(S), Hermitian(R)))
        @test dot(H(S[1:0, 1:0]), H(R[1:0, 1:0])) === zero(typeof(dot(Hermitian(S), Hermitian(R))))
    end
    @test compare(B -> dot(Hermitian(B), Hermitian(B)), JLArray, rand(Bool, 4, 4))
    @test compare((x, d) -> rdiv!(x, Diagonal(d)), JLArray, rand(Float32, 3), rand(Float32, 1) .+ 1)
    @test compare((x, d) -> x / Diagonal(d), JLArray, rand(Float32, 3), rand(Float32, 1) .+ 1)
    @testset "operands of different shapes, $T" for T in (Float32, ComplexF32)
        A, x = rand(T, 4, 3), rand(T, 6)
        @test compare((A, x) -> axpy!(T(2), view(A, 1:2, :), x), JLArray, A, x)
        @test compare((x, A) -> axpy!(T(2), x, view(A, 1:2, :)), JLArray, x, A)
        @test compare((A, x) -> axpby!(T(2), view(A, 1:2, :), T(3), x), JLArray, A, x)
        @test compare((A, x) -> axpby!(T(2), view(A, 1:2, :), false, x), JLArray, A, x)
    end
end

# a type without a COO counterpart must hit a MethodError, not recurse (#780)
testsuite["sparse/coo_type"] = quote
    import GPUArrays
    @test_throws MethodError GPUArrays.coo_type(sparse([1], [1], [1.0], 2, 2))
end

runtests(GPUArrays, args; init_code, init_worker_code, testsuite)
