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

# a type without a COO counterpart must hit a MethodError, not recurse (#780)
testsuite["sparse/coo_type"] = quote
    import GPUArrays
    @test_throws MethodError GPUArrays.coo_type(sparse([1], [1], [1.0], 2, 2))
end

testsuite["storage finalizers"] = quote
    using GPUArrays: GPUArrays, DataRef, unsafe_free!

    freed = []
    ref = DataRef(obj -> push!(freed, obj), 1)
    ref2 = copy(ref)
    unsafe_free!(ref)
    @test isempty(freed)
    unsafe_free!(ref2)
    @test freed == [1]
    unsafe_free!(DataRef(2))    # without a finalizer

    # different finalizers for the same type of storage: functions, closures and callables
    empty!(freed)
    refs = [DataRef(obj -> push!(freed, :a), Ref(1)), DataRef(obj -> push!(freed, :b), Ref(1)),
            DataRef(Returns(nothing), Ref(1)), DataRef(Base.Fix1(push!, freed), Ref(1))]
    @test isconcretetype(eltype(refs))
    foreach(unsafe_free!, refs)
    @test freed[1:2] == [:a, :b] && freed[3][] == 1 && length(freed) == 3

    @test_throws "oops" unsafe_free!(DataRef(_ -> error("oops"), 1))

    # storage from a package image isn't freed, as the pointer to its finalizer is stale
    mktempdir() do dir
        pkg = joinpath(dir, "ImageStorage")
        mkpath(joinpath(pkg, "src"))
        write(joinpath(pkg, "Project.toml"), """
            name = "ImageStorage"
            uuid = "7c9d2a57-3f0e-4b52-9d0b-6f1d0c1f3a11"
            [deps]
            GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
            """)
        write(joinpath(pkg, "src", "ImageStorage.jl"), """
            module ImageStorage
            using GPUArrays: DataRef
            const freed = Int[]
            free(obj) = push!(freed, obj[])
            const ref = DataRef(free, Ref(1))
            end
            """)
        script = """
            push!(LOAD_PATH, $(repr(dir)))
            using ImageStorage: ref, free, freed
            using GPUArrays: DataRef, unsafe_free!
            unsafe_free!(ref)
            unsafe_free!(DataRef(free, Ref(2)))
            freed == [2] || error("freed \$freed")
            """
        depot = join([dir; DEPOT_PATH], Sys.iswindows() ? ';' : ':')
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
        @test success(pipeline(addenv(cmd, "JULIA_DEPOT_PATH" => depot); stderr))
    end
end

# not part of the testsuite, as other back-ends handle these cases differently
testsuite["sparse/JLArrays"] = quote
    using LinearAlgebra
    @testset "$F" for F in (JLSparseMatrixCSC, JLSparseMatrixCSR)
        A = sparse(Float32[1 2; Inf 4])
        dA = F(A)
        D = Diagonal(Float32[0, 2, 3])
        @test collect(kron(dA, D)) == kron(A, D)
        @test collect(kron(D, dA)) == kron(D, A)
        @test collect(kron(transpose(dA), D)) == kron(transpose(A), D)

        @test iszero(collect(triu(dA, typemax(Int))))
        @test iszero(collect(tril(dA, typemin(Int))))
        dU = F(SparseMatrixCSC{Float32, UInt32}(A))
        @test collect(triu(dU)) == triu(A)
        @test collect(tril(dU)) == tril(A)

        @test collect(reshape(dA, (4,))) == reshape(collect(A), 4, 1)
        @test_throws ArgumentError reshape(dA, (2, 1, 2))
        @test_throws DimensionMismatch reshape(dA, (3, 1))
    end
end

runtests(GPUArrays, args; init_code, init_worker_code, testsuite)
