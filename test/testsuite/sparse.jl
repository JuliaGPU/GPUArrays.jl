using SparseArrays
using SparseArrays: nonzeroinds, nonzeros, rowvals, getcolptr
using GPUArrays.Serialization: serialize, deserialize
using GPUArrays: GPUSparseMatrixCSR, GPUSparseMatrixCSC, GPUSparseMatrixCOO, GPUSparseVector,
                 AbstractGPUSparseArray, check_structure

# Back-ends run every testsuite as its own test, so the sections are registered separately.
for (name, sections) in ("construction" => (:construction, :allocation, :transfer, :kernels, :display, :indexing),
                         "conversions" => (:conversions, :dense_conversions),
                         "assembly" => (:assembly,),
                         "products" => (:products,),
                         "spgemm" => (:spgemm,),
                         "structure" => (:structure, :slicing),
                         "broadcasting/vector" => (:broadcasting_vector,),
                         "broadcasting/matrix" => (:broadcasting_matrix, :broadcasting_mixed),
                         "reductions" => (:mapreduce, :linalg, :iszero, :bool),
                         "semantics" => (:semantics, :misc),
                         "pointers" => (:pointers,),
                         "generic" => (:generic,))
    @eval @testsuite $("sparse/$name") (AT, eltypes)->begin
        # the generic sparse formats use `AT`'s vectors as storage; plain arrays have no device
        AT <: AbstractGPUArray || return
        # nothing may fall back to scalar indexing unless a test asks for it
        GPUArrays.allowscalar(false)
        # the kernels only depend on the kind of element type; back-ends call vendor libraries
        # for products of the types of BLAS
        eltypes = representative_eltypes(eltypes; keep=$(name in ("products", "spgemm") ? (Float64, ComplexF64) : ()))
        $((:($(Symbol(:sparse_, section))(AT, eltypes)) for section in sections)...)
    end
end

const sparse_matrix_formats = (GPUSparseMatrixCSR, GPUSparseMatrixCSC, GPUSparseMatrixCOO)

# A GPU sparse matrix of format `S` with the entries of `A`, built directly from buffers
# computed on the host, so that the tests do not depend on the conversions they test.
function gpu_sparse(AT, S::Type, A::SparseMatrixCSC)
    if S <: GPUSparseMatrixCSC
        GPUSparseMatrixCSC(AT(getcolptr(A)), AT(rowvals(A)), AT(nonzeros(A)), size(A))
    else
        # the CSC buffers of the transpose are the CSR buffers of `A`
        At = copy(transpose(A))
        if S <: GPUSparseMatrixCSR
            GPUSparseMatrixCSR(AT(getcolptr(At)), AT(rowvals(At)), AT(nonzeros(At)), size(A))
        else
            rows = similar(rowvals(At))
            for i in 1:size(A, 1), k in nzrange(At, i)
                rows[k] = i
            end
            GPUSparseMatrixCOO(AT(rows), AT(rowvals(At)), AT(nonzeros(At)), size(A))
        end
    end
end
gpu_sparse(AT, x::SparseVector) = GPUSparseVector(AT(nonzeroinds(x)), AT(nonzeros(x)), length(x))

# `sprand`/`sprandn` can produce *stored* zeros: with a coarse element type like Float16,
# `rand` returns an exact zero about once every 2048 draws, so roughly one in 60 vectors
# here contains one. That's a valid sparse array, but CPU and GPU implementations
# legitimately disagree on what to do with it -- `x .* 1` drops stored zeros on the CPU
# while our kernels preserve the structure -- so the structural comparisons below fail at
# random. Keep the inputs canonical instead, and test stored zeros explicitly.
sprand_nozeros(args...) = dropzeros!(sprand(args...))
sprandn_nozeros(args...) = dropzeros!(sprandn(args...))

# a random matrix with an empty row and column, a dense row, and a stored zero
function sprand_awkward(::Type{T}, m, n; Ti=Int) where {T}
    A = Matrix(sprand_nozeros(T, m, n, 0.3))
    A[1, :] .= rand(T, n) .+ one(T)
    A[:, 2] .= zero(T)
    A[3, :] .= zero(T)
    S = SparseMatrixCSC{T,Ti}(sparse(A))
    nonzeros(S)[end] = zero(T)
    return S
end

# the same entries, and the same explicitly stored ones
same_sparse(A::SparseMatrixCSC, B::SparseMatrixCSC) =
    size(A) == size(B) && getcolptr(A) == getcolptr(B) && rowvals(A) == rowvals(B) &&
    nonzeros(A) == nonzeros(B)
same_sparse(x::SparseVector, y::SparseVector) =
    length(x) == length(y) && nonzeroinds(x) == nonzeroinds(y) && nonzeros(x) == nonzeros(y)
same_sparse(A::AbstractGPUSparseArray, B) = same_sparse(host(A), B)
# the same structure, with values that only need to be close (e.g. products of floats)
function same_sparse_approx(A::AbstractGPUSparseArray, B::SparseMatrixCSC)
    C = host(A)
    size(C) == size(B) && getcolptr(C) == getcolptr(B) && rowvals(C) == rowvals(B) &&
        nonzeros(C) ≈ nonzeros(B)
end
# the index type of a small matrix when none is given
default_indtype(AT, ET) = GPUArrays.sparse_indtype(AT(ET[]), Int, 100)
host(A::AbstractGPUSparseArray) = ndims(A) == 1 ? SparseVector(A) : SparseMatrixCSC(A)

# the result of a reduction on the host, whether it is a scalar or an array
reduced(x::Number) = x
reduced(x::AbstractArray) = Array(x)

function sparse_construction(AT, eltypes)
    @testset "construction and properties" begin
        @testset "$S{$ET, $Ti}" for S in sparse_matrix_formats, ET in eltypes, Ti in (Int32, Int64)
            A = sprand_awkward(ET, 10, 8; Ti)
            dA = gpu_sparse(AT, S, A)
            @test dA isa S{ET,Ti}
            @test dA isa AbstractGPUSparseArray{ET,Ti,2}
            @test size(dA) == (10, 8)
            @test length(dA) == 80
            @test ndims(dA) == 2
            @test nnz(dA) == nnz(A)
            @test issparse(dA)
            @test SparseArrays.indtype(dA) == Ti
            @test nonzeros(dA) isa AT{ET}
            check_structure(dA)
            @test same_sparse(SparseMatrixCSC(dA), A)
            @test SparseMatrixCSC(dA) isa SparseMatrixCSC{ET,Ti}
            @test Array(dA) == Array(A)
            @test collect(dA) == Array(A)
            @test get_backend(dA) == get_backend(AT(ET[]))
            if S <: GPUSparseMatrixCSC
                @test Array(getcolptr(dA)) == getcolptr(A)
                @test Array(rowvals(dA)) == rowvals(A)
            end
        end

        @testset "vector $ET, $Ti" for ET in eltypes, Ti in (Int32, Int64)
            x = SparseVector{ET,Ti}(sprand_nozeros(ET, 20, 0.3))
            dx = gpu_sparse(AT, x)
            @test dx isa GPUSparseVector{ET,Ti}
            @test size(dx) == (20,)
            @test nnz(dx) == nnz(x)
            @test Array(nonzeroinds(dx)) == nonzeroinds(x)
            @test Array(rowvals(dx)) == nonzeroinds(x)
            @test Array(nonzeros(dx)) == nonzeros(x)
            check_structure(dx)
            @test same_sparse(SparseVector(dx), x)
            @test Array(dx) == Array(x)
        end

        @testset "shapes" begin
            ET = first(eltypes)
            for (m, n) in ((0, 0), (0, 4), (4, 0), (5, 3)), S in sparse_matrix_formats
                A = spzeros(ET, m, n)
                dA = gpu_sparse(AT, S, A)
                check_structure(dA)
                @test same_sparse(SparseMatrixCSC(dA), A)
                @test Array(dA) == zeros(ET, m, n)
            end
            for n in (0, 5)
                x = spzeros(ET, n)
                @test same_sparse(SparseVector(gpu_sparse(AT, x)), x)
            end
        end

        @testset "checks" begin
            ET = first(eltypes)
            ptr = AT(Int32[1, 2, 3])
            ind = AT(Int32[1, 2])
            val = AT(ET[1, 2])
            @test GPUSparseMatrixCSR(ptr, ind, val, (2, 2)) isa GPUSparseMatrixCSR
            # pointer length
            @test_throws ArgumentError GPUSparseMatrixCSR(ptr, ind, val, (3, 2))
            @test_throws ArgumentError GPUSparseMatrixCSC(ptr, ind, val, (2, 3))
            # buffer lengths
            @test_throws ArgumentError GPUSparseMatrixCSR(ptr, ind, AT(ET[1]), (2, 2))
            @test_throws ArgumentError GPUSparseMatrixCOO(ind, AT(Int32[1]), val, (2, 2))
            @test_throws ArgumentError GPUSparseVector(ind, AT(ET[1]), 2)
            # dimensions
            @test_throws ArgumentError GPUSparseMatrixCOO(ind, ind, val, (-1, 2))
            @test_throws ArgumentError GPUSparseVector(AT(Int8[1]), AT(ET[1]), 200)
            # the structure is only checked on request
            @test check_structure(GPUSparseMatrixCSR(AT(Int32[1, 3, 3]), AT(Int32[1, 2]), val, (2, 2))) isa GPUSparseMatrixCSR
            @test_throws ArgumentError check_structure(GPUSparseMatrixCSR(AT(Int32[1, 3, 3]), AT(Int32[2, 1]), val, (2, 2)))
            @test_throws ArgumentError check_structure(GPUSparseMatrixCSC(AT(Int32[1, 2, 3]), AT(Int32[1, 3]), val, (2, 2)))
            @test_throws ArgumentError check_structure(GPUSparseMatrixCOO(AT(Int32[2, 1]), AT(Int32[1, 1]), val, (2, 2)))
            @test_throws ArgumentError check_structure(GPUSparseMatrixCOO(AT(Int32[1, 1]), AT(Int32[1, 1]), val, (2, 2)))
            @test_throws ArgumentError check_structure(GPUSparseVector(AT(Int32[2, 2]), val, 3))
        end
    end
end

function sparse_allocation(AT, eltypes)
    @testset "allocation" begin
        @testset "$S" for S in sparse_matrix_formats
            ET = first(eltypes)
            A = sprand_awkward(ET, 6, 7; Ti=Int32)
            dA = gpu_sparse(AT, S, A)

            # structure-preserving
            B = similar(dA)
            @test B isa S{ET,Int32}
            @test nnz(B) == nnz(dA)
            copyto!(nonzeros(B), nonzeros(dA))
            @test same_sparse(B, A)
            B = similar(dA, Float32)
            @test B isa S{Float32,Int32}
            @test nnz(B) == nnz(dA)
            B = similar(dA, Float32, Int64)
            @test B isa S{Float32,Int64}
            @test nnz(B) == nnz(dA)

            # without stored entries
            for dims in ((6, 7), (3, 4))
                B = similar(dA, Float32, dims)
                @test B isa S{Float32,Int32}
                @test size(B) == dims
                @test nnz(B) == 0
                check_structure(B)
            end
            B = similar(dA, (3, 4))
            @test B isa S{ET,Int32}
            B = similar(dA, Float32, (5,))
            @test B isa GPUSparseVector{Float32,Int32}
            @test length(B) == 5 && nnz(B) == 0
            B = similar(dA, Float32, (2, 3, 4))
            @test B isa AT{Float32,3}
            B = zero(dA)
            @test B isa S{ET,Int32}
            @test size(B) == size(dA) && nnz(B) == 0

            # copies share nothing with the original
            B = copy(dA)
            @test B isa S{ET,Int32}
            @test same_sparse(B, A)
            fill!(nonzeros(B), zero(ET))
            @test same_sparse(dA, A)
            B = S(dA)
            fill!(nonzeros(B), zero(ET))
            @test same_sparse(dA, A)

            # copyto! replaces the structure
            A2 = sprand_awkward(ET, 6, 7; Ti=Int32)
            dA2 = gpu_sparse(AT, S, A2)
            B = copy(dA)
            @test copyto!(B, dA2) === B
            @test same_sparse(B, A2)
            @test_throws DimensionMismatch copyto!(B, gpu_sparse(AT, S, spzeros(ET, 2, 2)))

            # densify
            D = AT(zeros(ET, 6, 7))
            @test copyto!(D, dA) === D
            @test Array(D) == Array(A)
            D = AT(ones(ET, 50))
            copyto!(D, dA)
            @test Array(D) == [vec(Array(A)); ones(ET, 8)]
        end

        @testset "vector" begin
            ET = first(eltypes)
            x = SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.3))
            dx = gpu_sparse(AT, x)
            @test similar(dx) isa GPUSparseVector{ET,Int32}
            @test similar(dx, Float32) isa GPUSparseVector{Float32,Int32}
            @test similar(dx, Float32, Int64) isa GPUSparseVector{Float32,Int64}
            @test nnz(similar(dx, Float32, (20,))) == 0
            B = similar(dx, Float32, (4, 5))
            @test B isa GPUSparseMatrixCSC{Float32,Int32}
            @test nnz(B) == 0
            y = copy(dx)
            fill!(nonzeros(y), zero(ET))
            @test same_sparse(dx, x)
            y = zero(dx)
            @test nnz(y) == 0
            y = gpu_sparse(AT, SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.5)))
            copyto!(y, dx)
            @test same_sparse(y, x)
            D = AT(zeros(ET, 20))
            copyto!(D, dx)
            @test Array(D) == Array(x)
        end
    end
end

function sparse_transfer(AT, eltypes)
    @testset "adapt" begin
        ET = first(eltypes)
        A = sprand_awkward(ET, 6, 7; Ti=Int32)
        x = SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.3))

        # structural: keep format, element and index types
        dA = adapt(AT, A)
        @test dA isa GPUSparseMatrixCSC{ET,Int32}
        @test nonzeros(dA) isa AT
        @test same_sparse(dA, A)
        dx = adapt(AT, x)
        @test dx isa GPUSparseVector{ET,Int32}
        @test same_sparse(dx, x)
        @test adapt(AT, dA) === dA

        # to the host
        B = adapt(Array, dA)
        @test B isa SparseMatrixCSC{ET,Int32}
        @test same_sparse(B, A)
        @test adapt(Array, dx) isa SparseVector{ET,Int32}
        for S in (GPUSparseMatrixCSR, GPUSparseMatrixCOO)
            B = adapt(Array, gpu_sparse(AT, S, A))
            @test B isa S{ET,Int32,Vector{Int32},Vector{ET}}
            @test same_sparse(SparseMatrixCSC(B), A)
        end

        # a target with an element type only converts the values
        T = ET <: Complex ? ComplexF32 : Float32
        if T in eltypes
            dB = adapt(AT{T}, A)
            @test dB isa GPUSparseMatrixCSC{T,Int32}
            @test Array(dB) ≈ Array(A)
            @test adapt(Array{T}, dA) isa SparseMatrixCSC{T,Int32}
        end

        # to an explicit sparse type
        dB = adapt(GPUSparseMatrixCSR, dA)
        @test dB isa GPUSparseMatrixCSR{ET,Int32}
        @test nonzeros(dB) isa AT
        @test same_sparse(dB, A)
        @test_throws ArgumentError adapt(GPUSparseMatrixCSR, A)
    end

    @testset "copyto! between host and device" begin
        ET = first(eltypes)
        A = sprand_awkward(ET, 6, 7; Ti=Int32)
        x = SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.3))

        # the destination can have more or fewer entries, and other element and index types
        for S in sparse_matrix_formats
            dA = gpu_sparse(AT, S, A)
            for B in (spzeros(ET, Int32, 6, 7), sparse(ones(ET, 6, 7)),
                      spzeros(widen(ET), Int64, 6, 7))
                @test copyto!(B, dA) === B
                @test same_sparse(B, A)
            end
            B = sparse(ones(ET, 6, 7))
            @test copyto!(B, zero(dA)) == spzeros(ET, 6, 7)
            @test nnz(B) == 0
            # (SparseArrays would reshape, or replace the first elements)
            for dims in ((7, 6), (6, 8), (6, 6))
                @test_throws DimensionMismatch copyto!(spzeros(ET, dims...), dA)
            end
        end
        for y in (spzeros(ET, Int32, 20), sparsevec(ones(ET, 20)), spzeros(widen(ET), Int64, 20))
            @test copyto!(y, gpu_sparse(AT, x)) === y
            @test same_sparse(y, x)
        end
        @test_throws DimensionMismatch copyto!(spzeros(ET, 21), gpu_sparse(AT, x))
        # (a back-end may not support the element type of the destination)
        @test copyto!(spzeros(2), gpu_sparse(AT, sparsevec([2], Float32[0.5], 2))) == [0, 0.5]
        # as many entries as the index type of the destination can address
        y = SparseVector(127, Int8[], ET[])
        @test nnz(copyto!(y, gpu_sparse(AT, sparsevec(ones(ET, 127))))) == 127

        for B in (spzeros(ET, Int32, 6, 7), sparse(ones(ET, 6, 7)))
            dB = gpu_sparse(AT, GPUSparseMatrixCSC, B)
            for src in (A, SparseMatrixCSC{widen(ET),Int64}(A))
                @test copyto!(dB, src) === dB
                @test same_sparse(check_structure(dB), A)
            end
            @test_throws DimensionMismatch copyto!(dB, spzeros(ET, 7, 6))
        end
        for y in (spzeros(ET, Int32, 20), sparsevec(ones(ET, 20)))
            dy = gpu_sparse(AT, y)
            for src in (x, SparseVector{widen(ET),Int64}(x))
                @test copyto!(dy, src) === dy
                @test same_sparse(check_structure(dy), x)
            end
            @test_throws DimensionMismatch copyto!(dy, spzeros(ET, 21))
        end

        # a value that can't be converted leaves the destination alone
        old, new = sparse(Int8[1 0; 0 2]), sparse(Int32[0 300; 0 0])
        dst = copy(old)
        @test_throws InexactError copyto!(dst, gpu_sparse(AT, GPUSparseMatrixCSC, new))
        @test same_sparse(dst, old)
        dst = gpu_sparse(AT, GPUSparseMatrixCSC, old)
        @test_throws InexactError copyto!(dst, new)
        @test same_sparse(dst, old)
    end
end

@kernel function sparse_rowsum_kernel(out, A)
    row = @index(Global, Linear)
    acc = zero(eltype(out))
    for k in A.rowPtr[row]:(A.rowPtr[row+1] - 1)
        acc += A.nzVal[k]
    end
    out[row] = acc
end

@kernel function sparse_colsum_kernel(out, A)
    col = @index(Global, Linear)
    acc = zero(eltype(out))
    for k in nzrange(A, col)
        acc += nonzeros(A)[k]
    end
    out[col] = acc
end

function sparse_kernels(AT, eltypes)
    @testset "user kernels" begin
        ET = first(filter(isrealfloattype, eltypes))
        A = sprand_awkward(ET, 8, 6)
        dA = gpu_sparse(AT, GPUSparseMatrixCSR, A)
        out = AT(zeros(ET, 8))
        sparse_rowsum_kernel(get_backend(dA))(out, dA; ndrange=8)
        @test Array(out) ≈ vec(sum(A; dims=2))
        dA = gpu_sparse(AT, GPUSparseMatrixCSC, A)
        out = AT(zeros(ET, 6))
        sparse_colsum_kernel(get_backend(dA))(out, dA; ndrange=6)
        @test Array(out) ≈ vec(sum(A; dims=1))
    end
end

function sparse_display(AT, eltypes)
    @testset "display" begin
        ET = first(eltypes)
        A = sprand_awkward(ET, 6, 7; Ti=Int32)
        for S in sparse_matrix_formats
            dA = gpu_sparse(AT, S, A)
            str = summary(dA)
            @test str == "6×7 $(nameof(S)){$ET, Int32} with $(nnz(A)) stored entries in $(nameof(AT))"
            # the entries are rendered as for the host matrix (on some Julia versions,
            # SparseArrays' MIME show draws large matrices as braille patterns instead)
            host_str = sprint(Base.print_array, A; context=(:compact=>true, :typeinfo=>ET))
            dev_str = sprint(show, MIME"text/plain"(), dA)
            @test split(dev_str, '\n'; limit=2)[2] == host_str
            @test sprint(show, dA) == sprint(show, A)
        end
        x = SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.3))
        dx = gpu_sparse(AT, x)
        @test startswith(summary(dx), "20-element GPUSparseVector{$ET, Int32} with $(nnz(x)) stored")
        host_str = sprint(show, MIME"text/plain"(), x)
        dev_str = sprint(show, MIME"text/plain"(), dx)
        @test split(dev_str, '\n')[2:end] == split(host_str, '\n')[2:end]
        @test sprint(show, dx) == sprint(show, x)
        @test sprint(show, MIME"text/plain"(), gpu_sparse(AT, spzeros(ET, 3))) ==
              summary(gpu_sparse(AT, spzeros(ET, 3)))
    end
end

function sparse_indexing(AT, eltypes)
    @testset "indexing" begin
        ET = first(eltypes)
        A = sprand_awkward(ET, 6, 7)
        # scalar indexing is allowed if the dense arrays allow it (e.g. shared memory)
        scalar_allowed = try
            AT(ET[1])[1]
            true
        catch err
            err isa ErrorException || rethrow()
            false
        end
        @testset "$S" for S in sparse_matrix_formats
            dA = gpu_sparse(AT, S, A)
            if scalar_allowed
                @test dA[1, 1] == A[1, 1]
            else
                @test_throws ErrorException dA[1, 1]
            end
            @allowscalar begin
                @test all(dA[i, j] == A[i, j] for i in 1:6, j in 1:7)
                @test dA[(2, 3)] == A[2, 3]
                @test dA[end] == A[end]
                @test dA[5] == A[5]
            end
            @test_throws BoundsError dA[0, 1]
            @test_throws BoundsError dA[7, 1]
            @test_throws BoundsError dA[1, 8]
            @test same_sparse(dA[:, :], A)
            @test_throws ArgumentError dA[1, 1] = one(ET)
        end
        x = sprand_nozeros(ET, 20, 0.3)
        dx = gpu_sparse(AT, x)
        @allowscalar begin
            @test all(dx[i] == x[i] for i in 1:20)
            @test dx[end] == x[end]
        end
        @test_throws BoundsError dx[21]
        @test same_sparse(dx[:], x)
        @test_throws ArgumentError dx[1] = one(ET)
    end
end

function sparse_conversions(AT, eltypes)
    @testset "conversions" begin
        @testset "$ET" for ET in eltypes
            A = sprand_awkward(ET, 9, 7; Ti=Int32)
            dcsr = gpu_sparse(AT, GPUSparseMatrixCSR, A)
            dcsc = gpu_sparse(AT, GPUSparseMatrixCSC, A)

            # between CSR and CSC
            B = GPUSparseMatrixCSC(dcsr)
            @test B isa GPUSparseMatrixCSC{ET,Int32}
            check_structure(B)
            @test same_sparse(B, A)
            B = GPUSparseMatrixCSR(dcsc)
            @test B isa GPUSparseMatrixCSR{ET,Int32}
            check_structure(B)
            @test same_sparse(B, A)
            @test convert(GPUSparseMatrixCSR, dcsr) === dcsr
            @test same_sparse(convert(GPUSparseMatrixCSR, dcsc), A)

            # element and index types
            B = GPUSparseMatrixCSR{ET,Int64}(dcsc)
            @test B isa GPUSparseMatrixCSR{ET,Int64}
            @test same_sparse(B, SparseMatrixCSC{ET,Int64}(A))
            B = GPUSparseMatrixCSC{ET,Int64}(dcsc)
            @test B isa GPUSparseMatrixCSC{ET,Int64}
            @test same_sparse(B, A)
            if ET <: Real && Float32 in eltypes
                B = GPUSparseMatrixCSC{Float32}(dcsr)
                @test B isa GPUSparseMatrixCSC{Float32,Int32}
                @test Array(B) ≈ Array(A)
            end
            @test_throws ArgumentError GPUSparseMatrixCSR{ET,Int8}(gpu_sparse(AT, GPUSparseMatrixCSR, spzeros(ET, 200, 2)))

            # materializing transposes into the opposite format
            B = GPUSparseMatrixCSC(transpose(dcsr))
            @test B isa GPUSparseMatrixCSC{ET,Int32}
            @test same_sparse(B, copy(transpose(A)))
            B = GPUSparseMatrixCSR(adjoint(dcsc))
            @test B isa GPUSparseMatrixCSR{ET,Int32}
            @test same_sparse(B, copy(adjoint(A)))

            # shapes
            for (m, n) in ((0, 0), (0, 4), (4, 0))
                Z = spzeros(ET, Int32, m, n)
                @test same_sparse(GPUSparseMatrixCSC(gpu_sparse(AT, GPUSparseMatrixCSR, Z)), Z)
                @test same_sparse(GPUSparseMatrixCSR(gpu_sparse(AT, GPUSparseMatrixCSC, Z)), Z)
            end

            # the host arrays have no storage to convert to
            @test_throws ArgumentError GPUSparseMatrixCSR(A)
        end
    end
end

function sparse_broadcasting_vector(AT, eltypes)
    @testset "SparseVector broadcasting" begin
        @testset "$ET" for ET in eltypes
            m  = 64
            p  = 0.5
            x  = sprand_nozeros(ET, m, p)
            dx = gpu_sparse(AT, x)

            # zero-preserving
            y  = x  .* ET(1)
            dy = dx .* ET(1)
            @test dy isa GPUSparseVector{ET}
            @test collect(SparseArrays.nonzeroinds(dy)) == collect(SparseArrays.nonzeroinds(dx))
            @test collect(SparseArrays.nonzeroinds(dy)) == SparseArrays.nonzeroinds(y)
            @test collect(SparseArrays.nonzeros(dy))    == SparseArrays.nonzeros(y)
            @test y == SparseVector(dy)

            # not zero-preserving
            y  = x  .+ ET(1)
            dy = dx .+ ET(1)
            @test dy isa AT{ET}
            hy = Array(dy)
            @test Array(y) == hy

            # involving something dense
            y  = x  .+ ones(ET, m)
            dy = dx .+ AT(ones(ET, m))
            @test dy isa AT{ET}
            @test Array(y) == Array(dy)

            # sparse to sparse
            dx = gpu_sparse(AT, x)
            y  = sprand_nozeros(ET, m, p)
            dy = gpu_sparse(AT, y)
            z  = x  .* y
            dz = dx .* dy
            @test dz isa GPUSparseVector{ET}
            @test z ≈ SparseVector(dz)

            # multiple inputs
            y  = sprand_nozeros(ET, m, p)
            w  = sprand_nozeros(ET, m, p)
            dy = gpu_sparse(AT, y)
            dx = gpu_sparse(AT, x)
            dw = gpu_sparse(AT, w)
            z  = @. x  * y  * w
            dz = @. dx * dy * dw
            @test dz isa GPUSparseVector{ET}
            @test z ≈ SparseVector(dz)

            y = sprand_nozeros(ET, m, p)
            w = sprand_nozeros(ET, m, p)
            dense_arr   = rand(ET, m)
            d_dense_arr = AT(dense_arr)
            dy = gpu_sparse(AT, y)
            dw = gpu_sparse(AT, w)
            z  = @. x  * y  * w  * dense_arr
            dz = @. dx * dy * dw * d_dense_arr
            @test dz isa AT{ET}
            @test Array(z) ≈ Array(dz)

            y  = sprand_nozeros(ET, m, p)
            dy = gpu_sparse(AT, y)
            dx = gpu_sparse(AT, x)
            z  = x  .* y  .* ET(2)
            dz = dx .* dy .* ET(2)
            @test dz isa GPUSparseVector{ET}
            @test z ≈ SparseVector(dz)

            # type-mismatching
            ## non-zero-preserving
            dx = gpu_sparse(AT, x)
            dy = dx .+ 1
            y  = x .+ 1
            @test dy isa AT{promote_type(ET, Int)}
            @test Array(y) == Array(dy)
            ## zero-preserving
            dy = dx .* 1
            y  = x  .* 1
            @test dy isa GPUSparseVector{promote_type(ET, Int)}
            @test collect(SparseArrays.nonzeroinds(dy))  == collect(SparseArrays.nonzeroinds(dx))
            @test collect(SparseArrays.nonzeroinds(dy))  == SparseArrays.nonzeroinds(y)
            @test collect(SparseArrays.nonzeros(dy)) == SparseArrays.nonzeros(y)
            @test y == SparseVector(dy)

            # without stored entries
            x  = spzeros(ET, m)
            dx = gpu_sparse(AT, x)
            y  = sprand_nozeros(ET, m, p)
            dy = gpu_sparse(AT, y)
            @test SparseVector(dx .* ET(2)) == x .* ET(2)
            @test SparseVector(dx .* dy) == x .* y
            @test Array(dx .+ dy) == Array(x .+ y)
            @test length(gpu_sparse(AT, spzeros(ET, 0)) .* gpu_sparse(AT, spzeros(ET, 0))) == 0
        end
    end

    # several sparse arguments, long enough that host-side processing of the combined
    # structure (e.g. sorting it through scalar indexing) would be noticeable
    @testset "long vectors" begin
        ET = first(filter(isrealfloattype, eltypes))
        m  = 10^4
        x  = sprand_nozeros(ET, m, 0.1)
        y  = sprand_nozeros(ET, m, 0.1)
        dx = gpu_sparse(AT, x)
        dy = gpu_sparse(AT, y)
        dz = dx .* dy
        @test dz isa GPUSparseVector{ET}
        @test SparseVector(dz) == x .* y
        @test Array(dx .+ dy) == Array(x .+ y)
    end
end

function sparse_broadcasting_matrix(AT, eltypes)
    @testset "SparseMatrix broadcasting" begin
        @testset "$S{$ET}" for S in (GPUSparseMatrixCSR, GPUSparseMatrixCSC), ET in eltypes
            m, n = 5, 6
            p   = 0.5
            x   = sprand_nozeros(ET, m, n, p)
            dx  = gpu_sparse(AT, S, x)
            # zero-preserving
            y  = x  .* ET(1)
            dy = dx .* ET(1)
            @test dy isa S{ET}
            @test y == SparseMatrixCSC(dy)
            # the output does not share buffers with the input
            fill!(nonzeros(dy), zero(ET))
            @test same_sparse(dx, x)

            # not zero-preserving
            y  = x  .+ ET(1)
            dy = dx .+ ET(1)
            @test dy isa AT{ET}
            @test Array(y) == Array(dy)

            # involving something dense
            y  = x  .* ones(ET, m, n)
            dy = dx .* AT(ones(ET, m, n))
            @test dy isa AT{ET}
            @test Array(y) == Array(dy)

            # multiple inputs
            y  = sprand_nozeros(ET, m, n, p)
            dy = gpu_sparse(AT, S, y)
            z  = x  .* y  .* ET(2)
            dz = dx .* dy .* ET(2)
            @test dz isa S{ET}
            @test z ≈ SparseMatrixCSC(dz)

            # multiple inputs
            w  = sprand_nozeros(ET, m, n, p)
            dw = gpu_sparse(AT, S, w)
            z  = x  .* y  .* w
            dz = dx .* dy .* dw
            @test dz isa S{ET}
            @test z ≈ SparseMatrixCSC(dz)

            # create a matrix with nnz < leading_dim
            x = spdiagm(m, m, 2=>rand(ET, m - 2))
            dx = gpu_sparse(AT, S, x)
            y = ET(3) * x
            dy = ET(3) * dx
            @test y == SparseMatrixCSC(dy)

            x = spdiagm(m, m, -2=>rand(ET, m - 2))
            dx = gpu_sparse(AT, S, x)
            y = ET(3) * x
            dy = ET(3) * dx
            @test y == SparseMatrixCSC(dy)

            # without rows or columns
            for dims in ((0, 4), (4, 0))
                x = spzeros(ET, dims...)
                dx = gpu_sparse(AT, S, x)
                @test same_sparse(SparseMatrixCSC(dx .* dx), x .* x)
                @test same_sparse(SparseMatrixCSC(dx .* ET(2)), x .* ET(2))
                @test size(dx .+ dx) == dims
            end

            # stored zeros are kept
            x = sprand_awkward(ET, 6, 7)
            dx = gpu_sparse(AT, S, x)
            @test nnz(dx .* ET(2)) == nnz(x)
        end
    end
end

function sparse_broadcasting_mixed(AT, eltypes)
    @testset "mixed-format broadcasting" begin
        @testset "$ET" for ET in eltypes
            A = sprand_awkward(ET, 6, 7)
            B = sprand_nozeros(ET, 6, 7, 0.4)
            # the result has the format of the first sparse argument
            for S in sparse_matrix_formats, S′ in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                dB = gpu_sparse(AT, S′, B)
                dC = dA .* dB
                @test dC isa S{ET}
                check_structure(dC)
                @test SparseMatrixCSC(dC) ≈ A .* B
                dC = dA .+ dB
                @test dC isa S{ET}
                @test SparseMatrixCSC(dC) ≈ A .+ B
                @test SparseMatrixCSC(dA + dB) ≈ A + B
                @test SparseMatrixCSC(dA - dB) ≈ A - B
                @test Array(dA .+ dB .+ ET(1)) ≈ Array(A .+ B .+ ET(1))
            end
            for S in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                @test SparseMatrixCSC(ET(2) * dA) == ET(2) * A
                @test SparseMatrixCSC(-dA) == -A
                three = ET(3)
                @test SparseMatrixCSC(map(v -> v * three, dA)) == map(v -> v * three, A)
                @test Array(map(+, AT(Matrix(B)), dA)) ≈ Matrix(B) + A
                @test SparseMatrixCSC(conj(dA)) == conj(A)
                @test Array(dA .* AT(Matrix(B))) ≈ Array(A .* Matrix(B))
            end
            @test_throws ErrorException gpu_sparse(AT, GPUSparseMatrixCSR, A) .* gpu_sparse(AT, sprand_nozeros(ET, 6, 0.5))

            # SparseArrays' own methods for sparse vectors are replaced
            x = sprand_nozeros(ET, 30, 0.3)
            y = sprand_nozeros(ET, 30, 0.3)
            dx, dy = gpu_sparse(AT, x), gpu_sparse(AT, y)
            @test SparseVector(dx + dy) ≈ x + y
            @test SparseVector(dx - dy) ≈ x - y
            for f in (+, -, *)
                @test SparseVector(map(f, dx, dy)) ≈ map(f, x, y)
                @test SparseVector(broadcast(f, dx, dy)) ≈ broadcast(f, x, y)
            end
            if ET <: Real
                @test SparseVector(map(max, dx, dy)) == map(max, x, y)
            end
            @test_throws DimensionMismatch dx + gpu_sparse(AT, sprand_nozeros(ET, 31, 0.3))
        end
    end
end

function sparse_mapreduce(AT, eltypes)
    @testset "SparseMatrix mapreduce" begin
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in eltypes
            m,n = 5,6
            p = 0.5
            x = sprand_nozeros(ET, m, n, p)
            dx = gpu_sparse(AT, S, x)

            # dim=:
            y  = sum(x)
            dy = sum(dx)
            @test y ≈ dy

            # `abs` may give an element type the back-end does not support (Complex{Int16})
            if Base.promote_op(abs, ET) in eltypes
                y  = mapreduce(abs, +, x)
                dy = mapreduce(abs, +, dx)
                @test y ≈ dy
                y  = mapreduce(abs, +, x, dims=1)
                dy = mapreduce(abs, +, dx, dims=1)
                @test y ≈ Array(dy)
                y  = mapreduce(abs, +, x, dims=2)
                dy = mapreduce(abs, +, dx, dims=2)
                @test y ≈ Array(dy)
                dy = mapreduce(abs, +, dx; init=zero(Base.promote_op(abs, ET)))
                y  = mapreduce(abs, +, x; init=zero(Base.promote_op(abs, ET)))
                @test y ≈ dy

                # test with a matrix with fully empty rows
                x = zeros(ET, m, n)
                x[2, :] .= -one(ET)
                x[2, end] = -ET(16)
                dx = gpu_sparse(AT, S, sparse(x))
                y  = mapreduce(abs, max, x)
                dy = mapreduce(abs, max, dx)
                @test y ≈ dy
            end

            # dim=1
            y  = sum(x, dims=1)
            dy = sum(dx, dims=1)
            @test y ≈ Array(dy)

            # dim=2
            y = sum(x, dims=2)
            dy = sum(dx, dims=2)
            @test y ≈ Array(dy)

            # result shapes follow Base
            @test size(sum(dx; dims=1)) == (1, n)
            @test size(sum(dx; dims=2)) == (m, 1)

            # functions that don't preserve zeros, with operators other than `+`
            o = one(ET)
            x  = sprand_nozeros(ET, m, n, p)
            dx = gpu_sparse(AT, S, x)
            for dims in (:, 1, 2)
                @test mapreduce(v -> v + o, *, x; dims) ≈ reduced(mapreduce(v -> v + o, *, dx; dims))
                if ET <: Real
                    @test mapreduce(v -> v + o, max, x; dims) ≈ reduced(mapreduce(v -> v + o, max, dx; dims))
                    @test mapreduce(v -> v - o, min, x; dims) ≈ reduced(mapreduce(v -> v - o, min, dx; dims))
                end
                @test mapreduce(v -> v + o, +, x; dims, init=zero(ET)) ≈ reduced(mapreduce(v -> v + o, +, dx; dims, init=zero(ET)))
                @test mapreduce(v -> v + o, *, x; dims, init=o) ≈ reduced(mapreduce(v -> v + o, *, dx; dims, init=o))
            end
            # an operator without a known neutral element, relying on `init`
            @test mapreduce(identity, (a, b) -> a + b, dx; init=zero(ET)) ≈ mapreduce(identity, (a, b) -> a + b, x; init=zero(ET))
            y = sparse([1, 2], [1, 3], ET[1, 2], 3, 3)
            dy = gpu_sparse(AT, S, y)
            @test mapreduce(v -> v + o, +, dy) == mapreduce(v -> v + o, +, y)
            @test mapreduce(v -> v + o, *, dy) == mapreduce(v -> v + o, *, y)
            if ET <: Real
                @test mapreduce(v -> v + o, max, dy) == mapreduce(v -> v + o, max, y)
            end

            # the stored values of a row or column don't start from zero
            if ET <: Real && !(ET <: Unsigned)
                x  = sparse(-rand(ET(1):ET(10), m, n))
                dx = gpu_sparse(AT, S, x)
                @test nnz(dx) == m * n
                for dims in (:, 1, 2)
                    @test maximum(x; dims) == reduced(maximum(dx; dims))
                    @test minimum(-x; dims) == reduced(minimum(gpu_sparse(AT, S, -x); dims))
                end
                # the same with some implicit zeros
                x[1, :] .= 0
                dropzeros!(x)
                dx = gpu_sparse(AT, S, x)
                for dims in (:, 1, 2)
                    @test maximum(x; dims) == reduced(maximum(dx; dims))
                end
            end

            # empty dimensions
            for (k, l) in ((0, n), (m, 0), (0, 0))
                x  = spzeros(ET, k, l)
                dx = gpu_sparse(AT, S, x)
                @test sum(dx) == sum(x)
                @test reduced(sum(dx; dims=1)) == sum(x; dims=1)
                @test reduced(sum(dx; dims=2)) == sum(x; dims=2)
                if Base.promote_op(abs, ET) in eltypes
                    T = Base.promote_op(abs, ET)
                    @test reduced(mapreduce(abs, +, dx; dims=1, init=zero(T))) == mapreduce(abs, +, x; dims=1, init=zero(T))
                end
            end
        end

        @testset "vector $ET" for ET in eltypes
            o = one(ET)
            x = sprand_nozeros(ET, 20, 0.3)
            dx = gpu_sparse(AT, x)
            @test sum(dx) ≈ sum(x)
            @test mapreduce(v -> v + o, *, dx) ≈ mapreduce(v -> v + o, *, x)
            @test sum(gpu_sparse(AT, spzeros(ET, 0))) == zero(ET)
        end
    end
end

function sparse_linalg(AT, eltypes)
    @testset "linear algebra" begin
        # sprandn only works on real or complex float types
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in filter(isfloattype, eltypes)
            m = 10
            A  = sprandn_nozeros(ET, m, m, 0.2)
            dA = gpu_sparse(AT, S, A)
            @test opnorm(A, Inf) ≈ opnorm(dA, Inf)
            @test opnorm(A, 1)   ≈ opnorm(dA, 1)
            @test_throws ArgumentError opnorm(dA, 2)
            for dims in ((0, 2), (2, 0)), p in (1, Inf)
                @test opnorm(gpu_sparse(AT, S, spzeros(ET, dims...)), p) == 0
            end
            for p in (1, 2, 3, Inf, -Inf, -2, -1, -0.5, 0)
                # (SparseArrays ignores the implicit zeros for negative orders)
                reference = p < 0 ? norm(Matrix(A), p) : norm(A, p)
                @test reference ≈ norm(dA, p)
            end
            @test norm(gpu_sparse(AT, S, spzeros(ET, 3, 3)), Inf) == 0
        end
    end
end

function sparse_iszero(AT, eltypes)
    @testset "iszero" begin
        @testset "$ET" for ET in eltypes
            m = 10
            x = sprand_nozeros(ET, m, 0.5)
            while iszero(x)
                x = sprand_nozeros(ET, m, 0.5)
            end
            @test !iszero(gpu_sparse(AT, x))
            @test iszero(gpu_sparse(AT, spzeros(ET, m)))
            @test iszero(gpu_sparse(AT, x) .* zero(ET))

            A = sparse(Matrix(x * transpose(x)))
            for S in sparse_matrix_formats
                @test !iszero(gpu_sparse(AT, S, A))
                @test iszero(gpu_sparse(AT, S, spzeros(ET, m, m)))
                # stored zeros
                @test iszero(gpu_sparse(AT, S, A .* zero(ET)))
            end
        end
    end
end

function sparse_bool(AT, eltypes)
    @testset "Bool" begin
        A = sprand(Bool, 8, 9, 0.4)
        B = sprand(Bool, 8, 9, 0.4)
        for S in (GPUSparseMatrixCSR, GPUSparseMatrixCSC)
            dA = gpu_sparse(AT, S, A)
            dB = gpu_sparse(AT, S, B)
            @test same_sparse(dA, A)
            @test Array(dA .& dB) == Array(A .& B)
            @test Array(dA .| dB) == Array(A .| B)
            @test sum(dA) == sum(A)
            @test reduced(sum(dA; dims=1)) == sum(A; dims=1)
            @test reduced(mapreduce(identity, |, dA; dims=2)) == mapreduce(identity, |, A; dims=2)
            @test same_sparse(GPUSparseMatrixCSC(gpu_sparse(AT, GPUSparseMatrixCSR, A)), A)
        end
    end
end

function sparse_dense_conversions(AT, eltypes)
    @testset "format and dense conversions" begin
        @testset "$ET" for ET in eltypes
            A = sprand_awkward(ET, 9, 7; Ti=Int32)
            # every pair of formats, exactly, including the stored zero
            for S in sparse_matrix_formats, S′ in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                B = S′(dA)
                @test B isa S′{ET,Int32}
                check_structure(B)
                @test same_sparse(B, A)
                # no hidden sharing with the source
                fill!(nonzeros(B), zero(ET))
                @test same_sparse(dA, A)
            end

            # transposes, into the same and the other formats
            for S in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                B = copy(transpose(dA))
                @test B isa S{ET,Int32}
                check_structure(B)
                @test same_sparse(B, copy(transpose(A)))
                B = copy(adjoint(dA))
                @test same_sparse(B, copy(adjoint(A)))
                @test same_sparse(permutedims(dA), permutedims(A))
                @test same_sparse(permutedims(dA, (1, 2)), A)
                for S′ in sparse_matrix_formats
                    @test same_sparse(S′(transpose(dA)), copy(transpose(A)))
                    @test same_sparse(S′(adjoint(dA)), copy(adjoint(A)))
                end
            end

            # COO matrices are constructed without a check, so other operations sort the entries
            # of unsorted ones, and combine repeated ones
            I, J, V = findnz(A)
            I, J, V = [reverse(I); I[1]], [reverse(J); J[1]], [reverse(V); V[1]]
            R = sparse(I, J, V, size(A)...)
            C = GPUSparseMatrixCOO(AT(I), AT(J), AT(V), size(A))
            for S in (GPUSparseMatrixCSR, GPUSparseMatrixCSC)
                B = S(C)
                check_structure(B)
                @test same_sparse(B, R)
            end
            @test SparseMatrixCSC(C) == R
            @test Array(C .+ C) == Array(R .+ R)
            @test Array(C[I[1], :]) == Array(R[I[1], :])
            @test Array(C[:, J[1]]) == Array(R[:, J[1]])
            E = gpu_sparse(AT, GPUSparseMatrixCSC, SparseMatrixCSC{ET,Int32}(one(ET) * LinearAlgebra.I, 7, 7))
            @test Array(copyto!(AT(ones(ET, size(R))), C)) == Array(AT(C)) == Array(R)
            @test Array(C * E) == Array(R)
            @test Array(mul!(similar(E, ET, size(R)), C, E)) == Array(R)

            # dense to sparse drops the zeros, like `sparse`
            D = Array(A)
            dD = AT(D)
            for S in sparse_matrix_formats
                B = S(dD)
                @test B isa S{ET,default_indtype(AT, ET)}
                check_structure(B)
                @test same_sparse(B, sparse(D))
                B = S{ET,Int32}(dD)
                @test B isa S{ET,Int32}
                @test same_sparse(B, SparseMatrixCSC{ET,Int32}(sparse(D)))
            end
            # (the index type of `sparse` is the back-end's choice: `Int` by default, but
            # back-ends that defaulted to `Cint` before GPUArrays 13 keep doing so)
            @test sparse(dD) isa GPUSparseMatrixCSC{ET}
            @test same_sparse(sparse(dD), sparse(D))
            for (fmt, S) in ((:csc, GPUSparseMatrixCSC), (:csr, GPUSparseMatrixCSR),
                             (:coo, GPUSparseMatrixCOO))
                dS = sparse(dD; fmt)
                @test dS isa S{ET}
                check_structure(dS)
                @test same_sparse(dS, sparse(D))
            end
            @test_throws ArgumentError sparse(dD; fmt=:unknown)
            for (m, n) in ((0, 0), (0, 3), (3, 0), (3, 4))
                Z = zeros(ET, m, n)
                for S in sparse_matrix_formats
                    @test same_sparse(S(AT(Z)), sparse(Z))
                end
            end

            # wrapped dense arrays
            for f in (transpose, adjoint, X -> view(X, :, 1:2:7), X -> PermutedDimsArray(X, (2, 1)))
                for S in sparse_matrix_formats
                    B = S(f(dD))
                    @test B isa S{ET}
                    check_structure(B)
                    @test same_sparse(B, sparse(Array(f(D))))
                end
                @test sparse(f(dD); fmt=:csr) isa GPUSparseMatrixCSR{ET}
                @test same_sparse(sparse(f(dD); fmt=:csr), sparse(Array(f(D))))
            end
            for f in (transpose, adjoint)
                @test same_sparse(sparse(f(view(dD, 1:3, 2:5))), sparse(Array(f(D[1:3, 2:5]))))
            end
            for f in (transpose, adjoint), v in (dD[:, 2], view(dD, :, 2))
                @test same_sparse(sparse(f(v)), sparse(Array(f(D[:, 2]))))
            end
            @test GPUSparseMatrixCSR{ET,Int32}(transpose(dD)) isa GPUSparseMatrixCSR{ET,Int32}
            for f in (Symmetric, UpperTriangular, UnitLowerTriangular)
                @test same_sparse(sparse(f(AT(D[1:7, :]))), sparse(Array(f(D[1:7, :]))))
            end
            d = ET[1, 0, 2]
            @test same_sparse(sparse(Diagonal(AT(d)); fmt=:coo), sparse(Diagonal(d)))
            for f in (GPUSparseVector, sparse, sparsevec)
                @test same_sparse(f(view(dD, 2, :)), sparse(D[2, :]))
            end

            x = Vector(sprand_nozeros(ET, 30, 0.3))
            dx = sparse(AT(x))
            @test dx isa GPUSparseVector{ET,default_indtype(AT, ET)}
            check_structure(dx)
            @test same_sparse(dx, sparse(x))
            @test GPUSparseVector{ET,Int32}(AT(x)) isa GPUSparseVector{ET,Int32}
            @test same_sparse(sparsevec(AT(x)), sparse(x))
            @test nnz(sparse(AT(zeros(ET, 0)))) == 0
        end
    end

    @testset "findnz" begin
        ET = first(eltypes)
        A = sprand_awkward(ET, 9, 7; Ti=Int32)
        I, J, V = findnz(A)
        # in particular for COO, whose conversion once recursed without end (CUDA.jl#3189)
        for S in sparse_matrix_formats
            dI, dJ, dV = findnz(gpu_sparse(AT, S, A))
            @test dI isa AT{Int32} && dJ isa AT{Int32} && dV isa AT{ET}
            @test Array(dI) == I && Array(dJ) == J && Array(dV) == V
        end
        x = SparseVector{ET,Int32}(sprand_nozeros(ET, 20, 0.3))
        dI, dV = findnz(gpu_sparse(AT, x))
        @test (Array(dI), Array(dV)) == findnz(x)
        @test all(isempty, findnz(gpu_sparse(AT, GPUSparseMatrixCOO, spzeros(ET, 3, 3))))
    end
end

# a callable that is not a `Function`
struct SparseSubtract end
(::SparseSubtract)(a, b) = a - b

function sparse_assembly(AT, eltypes)
    @testset "assembly" begin
        @testset "$ET" for ET in eltypes
            m, n = 7, 9
            N = 60
            # unordered, with many repeated coordinates
            I = rand(1:m, N)
            J = rand(1:n, N)
            V = rand(ET, N)
            dI, dJ, dV = AT(I), AT(J), AT(V)

            A = sparse(I, J, V, m, n)
            for fmt in (:csc, :csr, :coo)
                B = sparse(dI, dJ, dV, m, n; fmt)
                @test B isa GPUArrays.sparse_format(fmt){ET,default_indtype(AT, ET)}
                check_structure(B)
                @test SparseMatrixCSC(B) ≈ A
            end
            if ET <: Real
                @test same_sparse(sparse(dI, dJ, dV, m, n, max), sparse(I, J, V, m, n, max))
            end
            # a combine function that depends on the order of the repeated entries
            noncommutative(a, b) = a + a - b
            B = sparse(dI, dJ, dV, m, n, noncommutative)
            @test same_sparse(B, sparse(I, J, V, m, n, noncommutative))
            B = sparse(dI, dJ, dV, m, n, noncommutative; fmt=:csr)
            @test same_sparse(B, sparse(I, J, V, m, n, noncommutative))

            # repeated entries are folded in input order, also for `+`, which is not
            # associative in floating point
            if ET <: AbstractFloat
                big = ET(2)^(precision(ET) + 1)
                Is, Js, Vs = [2, 2, 2, 1], [3, 3, 3, 1], [big, -big, one(ET), one(ET)]
                @test same_sparse(sparse(AT(Is), AT(Js), AT(Vs), 2, 3), sparse(Is, Js, Vs, 2, 3))
                @test same_sparse(sparsevec(AT(Is), AT(Vs), 2), sparsevec(Is, Vs, 2))
            end
            # any callable
            @test same_sparse(sparse(dI, dJ, dV, m, n, SparseSubtract()), sparse(I, J, V, m, n, -))
            @test same_sparse(sparse(dI, dJ, dV, m, n; combine=(x, y) -> y, fmt=:csr),
                              sparse(I, J, V, m, n, (x, y) -> y))
            @test same_sparse(sparsevec(dI, dV, m, SparseSubtract()), sparsevec(I, V, m, -))

            # the dimensions follow from the coordinates
            @test size(sparse(dI, dJ, dV)) == size(sparse(I, J, V))
            # a single value, and index types
            @test same_sparse(sparse(dI, dJ, one(ET), m, n), sparse(I, J, one(ET), m, n))
            B = sparse(AT(Int32.(I)), AT(Int32.(J)), dV, m, n)
            @test B isa GPUSparseMatrixCSC{ET,Int32}
            @test SparseMatrixCSC(B) ≈ A
            # explicit zeros are kept, as in SparseArrays
            @test nnz(sparse(AT([1, 2]), AT([1, 2]), AT(zeros(ET, 2)), 2, 2)) == 2
            # nothing to assemble
            @test nnz(sparse(AT(Int[]), AT(Int[]), AT(ET[]), 3, 4)) == 0
            @test_throws ArgumentError sparse(dI, dJ, dV, m - 1, n)
            @test_throws ArgumentError sparse(dI, AT(J[1:end-1]), dV, m, n)

            # vectors
            x = sparsevec(I, V, m)
            dx = sparsevec(dI, dV, m)
            @test dx isa GPUSparseVector{ET,default_indtype(AT, ET)}
            check_structure(dx)
            @test SparseVector(dx) ≈ x
            @test same_sparse(sparsevec(dI, dV, m, noncommutative), sparsevec(I, V, m, noncommutative))
            @test length(sparsevec(dI, dV)) == length(sparsevec(I, V))
            @test same_sparse(sparsevec(dI, dV, noncommutative), sparsevec(I, V, noncommutative))

            # diagonals
            v = rand(ET, 5)
            w = rand(ET, 4)
            @test same_sparse(spdiagm(0 => AT(v), -1 => AT(w)), spdiagm(0 => v, -1 => w))
            for (m, n, k) in ((7, 6, 1), (6, 7, -1), (5, 6, 0), (6, 9, 2))
                dD = spdiagm(m, n, k => AT(w))
                check_structure(dD)
                @test same_sparse(dD, spdiagm(m, n, k => w))
            end
            @test same_sparse(spdiagm(2, 3, 1 => AT(ET[])), spdiagm(2, 3, 1 => ET[]))
            @test same_sparse(spdiagm(AT(v)), spdiagm(v))
            @test_throws DimensionMismatch spdiagm(3, 3, 1 => AT(v))
            @test same_sparse(spdiagm(0 => AT([true, false]), 0 => AT([true, true])),
                              spdiagm(0 => [true, false], 0 => [true, true]))
            # without diagonals, SparseArrays applies
            @test which(spdiagm, Tuple{Int,Int}).module === SparseArrays
        end

        @testset "Bool" begin
            I = rand(1:5, 40)
            J = rand(1:6, 40)
            V = rand(Bool, 40)
            # repeated entries are combined with `|` by default
            @test same_sparse(sparse(AT(I), AT(J), AT(V), 5, 6), sparse(I, J, V, 5, 6))
            @test same_sparse(sparse(AT(I), AT(J), true, 5, 6), sparse(I, J, true, 5, 6))
            @test same_sparse(sparsevec(AT(I), AT(V), 5), sparsevec(I, V, 5))
        end
    end
end

# the operand wrappers LinearAlgebra encodes as characters in the storage-level `mul!`
function sparse_operands(A::AbstractMatrix)
    ops = Any[identity, transpose, adjoint]
    if size(A, 1) == size(A, 2)
        append!(ops, [x -> Symmetric(x, :U), x -> Symmetric(x, :L)])
        eltype(A) <: Complex && append!(ops, [x -> Hermitian(x, :U), x -> Hermitian(x, :L)])
    end
    return ops
end

function sparse_products(AT, eltypes)
    @testset "products" begin
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in eltypes
            # every operand character for one real and one complex element type, a few for
            # the others
            all_ops = ET == first(eltypes) || ET == first(filter(iscomplextype, eltypes))
            A = sprand_awkward(ET, 7, 7; Ti=Int32)
            R = sprand_awkward(ET, 7, 5; Ti=Int32)    # rectangular
            dA = gpu_sparse(AT, S, A)
            dR = gpu_sparse(AT, S, R)
            α, β = ET(2), ET(3)

            # sparse × dense vector (with dense references: SparseArrays lacks some of
            # these products for some element types)
            for (M, dM) in ((A, dA), (R, dR)), op in (all_ops ? sparse_operands(M) : [identity, adjoint])
                x = rand(ET, size(op(M), 2))
                y = rand(ET, size(op(M), 1))
                @test Array(op(dM) * AT(x)) ≈ op(Matrix(M)) * x
                dy = AT(copy(y))
                @test mul!(dy, op(dM), AT(x), α, β) === dy
                @test Array(dy) ≈ α * (op(Matrix(M)) * x) + β * y
            end

            # sparse × dense matrix, and dense × sparse
            dense_ops = all_ops ? [identity, transpose, adjoint] : [identity]
            for (M, dM) in ((A, dA), (R, dR)), op in (all_ops ? sparse_operands(M) : [identity, transpose]), dop in dense_ops
                B = rand(ET, 4, size(op(M), 2))
                B = dop === identity ? permutedims(B) : B   # op(M) * dop(B)
                ref = op(Matrix(M)) * dop(B)
                @test Array(op(dM) * dop(AT(B))) ≈ ref
                C = rand(ET, size(ref))
                dC = AT(copy(C))
                mul!(dC, op(dM), dop(AT(B)), α, β)
                @test Array(dC) ≈ α * ref + β * C

                D = rand(ET, size(op(M), 1), 4)
                D = dop === identity ? permutedims(D) : D   # dop(D) * op(M)
                ref = dop(D) * op(Matrix(M))
                @test Array(dop(AT(D)) * op(dM)) ≈ ref
                @test dop(AT(D)) * op(dM) isa AT
                C = rand(ET, size(ref))
                dC = AT(copy(C))
                mul!(dC, dop(AT(D)), op(dM), α, β)
                @test Array(dC) ≈ α * ref + β * C
            end
            if all_ops
                # dense Symmetric and Hermitian operands
                B = rand(ET, 7, 7)
                for wrap in (Symmetric, Hermitian), uplo in (:U, :L)
                    @test Array(dA * wrap(AT(B), uplo)) ≈ A * wrap(B, uplo)
                    @test Array(wrap(AT(B), uplo) * dA) ≈ wrap(B, uplo) * A
                end
            end

            # with β = 0 the destination is write-only
            if ET <: AbstractFloat
                dy = AT(fill(ET(NaN), 7))
                mul!(dy, dA, AT(ones(ET, 7)), true, false)
                @test Array(dy) ≈ A * ones(ET, 7)
                dC = AT(fill(ET(NaN), 7, 3))
                mul!(dC, dA, AT(ones(ET, 7, 3)), true, false)
                @test Array(dC) ≈ A * ones(ET, 7, 3)
                dC = AT(fill(ET(NaN), 3, 7))
                mul!(dC, AT(ones(ET, 3, 7)), dA, true, false)
                @test Array(dC) ≈ ones(ET, 3, 7) * A
            end

            # sparse vector operands are densified
            x = sprand_nozeros(ET, 7, 0.5)
            dx = gpu_sparse(AT, x)
            @test dA * dx isa AT{ET,1}
            @test Array(dA * dx) ≈ A * Vector(x)
            @test Array(AT(Matrix(A)) * dx) ≈ Matrix(A) * Vector(x)
            dy = AT(ones(ET, 7))
            mul!(dy, dA, dx, α, β)
            @test Array(dy) ≈ α * (A * Vector(x)) + β * ones(ET, 7)

            # empty operands
            Z = spzeros(ET, 3, 0)
            @test Array(gpu_sparse(AT, S, Z) * AT(zeros(ET, 0))) == zeros(ET, 3)
            @test Array(gpu_sparse(AT, S, spzeros(ET, 0, 3)) * AT(ones(ET, 3))) == zeros(ET, 0)
            @test Array(gpu_sparse(AT, S, spzeros(ET, 3, 4)) * AT(ones(ET, 4, 2))) == zeros(ET, 3, 2)
            @test Array(AT(ones(ET, 2, 3)) * gpu_sparse(AT, S, spzeros(ET, 3, 4))) == zeros(ET, 2, 4)
            @test_throws DimensionMismatch dR * AT(ones(ET, 7))
        end

        @testset "$T" for T in (Int, Bool)
            A = sprand(T, 6, 5, 0.5)
            x = rand(T, 5)
            B = rand(T, 5, 3)
            D = rand(T, 3, 6)
            for S in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                @test Array(dA * AT(x)) == A * x
                @test Array(transpose(dA) * AT(rand(T, 6))) isa Vector
                @test Array(dA * AT(B)) == A * B
                @test Array(AT(D) * dA) == D * A
            end
        end

        # Float16 products accumulate in Float32. The entries are integers, whose sum is exact in
        # Float32, and too large for Float16: the result doesn't depend on the order of the terms.
        if Float16 in eltypes
            A = sprand(50, 200, 0.5, n -> Float16.(rand(1:63, n)))
            x = Float16.(rand(1:3, 200))
            ref = Float16.(Float32.(A) * Float32.(x))
            for S in sparse_matrix_formats
                @test Array(gpu_sparse(AT, S, A) * AT(x)) == ref
            end
        end
    end
end

function sparse_structure(AT, eltypes)
    @testset "structure" begin
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in eltypes
            A = sprand_awkward(ET, 7, 6; Ti=Int32)
            dA = gpu_sparse(AT, S, A)

            # removing entries, in place
            B = dropzeros!(copy(dA))
            @test B isa S{ET,Int32}
            check_structure(B)
            @test same_sparse(B, dropzeros(A))
            @test same_sparse(dropzeros(dA), dropzeros(A))
            @test nnz(dA) == nnz(A)
            if ET <: Real
                B = copy(dA)
                z = zero(ET)
                @test fkeep!((i, j, v) -> i != j && v > z, B) === B
                check_structure(B)
                @test same_sparse(B, fkeep!((i, j, v) -> i != j && v > z, copy(A)))
            end
            if !(ET <: Integer) && !(ET <: Complex{<:Integer})
                tol = real(ET)(0.5)
                @test same_sparse(droptol!(copy(dA), tol), droptol!(copy(A), tol))
                # a tolerance of a wider type is not rounded up to one of the values
                tiny = nextfloat(one(real(ET)))
                dT = gpu_sparse(AT, S, sparse([1], [1], ET[tiny], 1, 1))
                @test nnz(droptol!(copy(dT), prevfloat(widen(tiny)))) == 1
                @test nnz(droptol!(copy(dT), widen(tiny))) == 0
            end

            # triangular parts
            for k in (-2, 0, 1)
                @test same_sparse(triu(dA, k), triu(A, k))
                @test same_sparse(tril(dA, k), tril(A, k))
                @test triu(dA, k) isa S{ET,Int32}
                @test same_sparse(triu(transpose(dA), k), triu(copy(transpose(A)), k))
                @test same_sparse(tril(adjoint(dA), k), tril(copy(adjoint(A)), k))
            end
            @test same_sparse(triu(dA), triu(A))
            @test nnz(triu(dA, typemax(Int))) == nnz(tril(dA, typemin(Int))) == 0
            @test istriu(triu(dA)) && !istriu(dA)
            @test istril(tril(dA, -1), -1) && !istril(triu(dA, 1))
            @test isdiag(gpu_sparse(AT, S, spdiagm(0 => rand(ET, 4))))
            @test !isdiag(dA)
            Q = copy(A[1:6, 1:6])
            Q[1, 2] = Q[2, 1] = one(ET)
            dQ = gpu_sparse(AT, S, Q)
            @test istriu(UpperTriangular(dQ)) && !istril(UpperTriangular(dQ))
            @test istril(LowerTriangular(dQ)) && !istriu(LowerTriangular(dQ))
            dD = gpu_sparse(AT, S, spdiagm(0 => rand(ET, 4)))
            # (a diagonal matrix is both)
            @test istril(UpperTriangular(dD)) && istriu(LowerTriangular(dD))
            for T in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular),
                op in (identity, transpose, adjoint)
                M = Matrix(T(op(Matrix(Q))))
                W = T(op(dQ))
                @test sparse(W) isa S{ET,Int32}
                @test Array(check_structure(sparse(W))) == M
                @test all(k -> istriu(W, k) == istriu(M, k) && istril(W, k) == istril(M, k), -1:1)
            end

            # symmetry, also with a stored zero on one side only
            @test !issymmetric(dA) && !ishermitian(dA)
            H = sparse(Matrix(A[1:6, 1:6]) + Matrix(A[1:6, 1:6])')
            @test ishermitian(gpu_sparse(AT, S, H))
            @test issymmetric(gpu_sparse(AT, S, H)) == issymmetric(H)
            Z = sparse([1, 2], [2, 1], ET[1, 0], 2, 2)
            @test issymmetric(gpu_sparse(AT, S, Z)) == issymmetric(Z)
            if ET <: AbstractFloat
                Z = sparse([1, 2], [2, 1], ET[Inf, Inf], 2, 2)
                @test issymmetric(gpu_sparse(AT, S, Z))
            end

            # diagonals
            for k in (-3, 0, 2, 6, -7)
                d = diag(dA, k)
                @test d isa AT{ET}
                @test Array(d) == diag(A, k)
            end
            @test isempty(diag(dA, 7))
            @test isempty(diag(dA, -7))
            @test Array(diag(transpose(dA), -1)) == diag(transpose(A), -1)
            @test Array(diag(adjoint(dA), 1)) == diag(adjoint(A), 1)
            # (offsets of other integer types)
            @test Array(diag(dA, big(2))) == diag(A, 2)
            @test isempty(diag(dA, UInt(7))) && isempty(diag(dA, UInt(8)))
            @test_throws InexactError diag(dA, typemax(UInt))
            @test Array(diag(transpose(dA), UInt(1))) == diag(transpose(A), 1)
            dB = gpu_sparse(AT, S, spdiagm(130, 130, 128 => ET[1, 2]))
            @test Array(diag(transpose(dB), Int8(-128))) == ET[1, 2]
            @test Diagonal(dA) isa Diagonal{ET,<:AT{ET}}
            @test Array(Diagonal(dA).diag) == diag(A)
            @test tr(gpu_sparse(AT, S, A[1:6, 1:6])) ≈ tr(A[1:6, 1:6])

            # reshaping (SparseArrays gives a lazy wrapper), keeping the stored zero
            B = reshape(dA, 14, 3)
            @test B isa S{ET,Int32}
            check_structure(B)
            @test SparseMatrixCSC(B) == reshape(A, 14, 3)
            @test nnz(B) == nnz(A)
            @test SparseMatrixCSC(reshape(dA, (3, :))) == reshape(A, (3, :))
            @test_throws DimensionMismatch reshape(dA, 5, 5)
            @test reshape(dA, length(A)) isa GPUSparseVector{ET,Int32}
            @test SparseVector(reshape(dA, length(A))) == vec(A)
            @test_throws DimensionMismatch reshape(dA, 5)
            @test_throws ArgumentError reshape(dA, 7, 3, 2)
            x = vec(dA)
            @test x isa GPUSparseVector{ET,Int32}
            check_structure(x)
            @test SparseVector(x) == vec(A)
            @test nnz(x) == nnz(A)

            # Kronecker products
            B = SparseMatrixCSC{ET,Int32}(sprand_nozeros(ET, 3, 4, 0.5))
            dB = gpu_sparse(AT, S, B)
            @test same_sparse_approx(kron(dA, dB), kron(A, B))
            @test kron(dA, dB) isa S{ET,Int32}
            @test same_sparse_approx(kron(transpose(dA), dB), kron(copy(transpose(A)), B))
            v = rand(ET, 3)
            @test same_sparse_approx(kron(dA, Diagonal(AT(v))), kron(A, Diagonal(v)))
            @test same_sparse_approx(kron(Diagonal(AT(v)), dB), kron(Diagonal(v), B))
            # (with a diagonal on the host)
            @test Array(kron(dA, I(3))) ≈ kron(Array(A), I(3))
            @test Array(kron(I(2), transpose(dB))) ≈ kron(I(2), transpose(Array(B)))
            for opa in (identity, transpose, adjoint), opb in (identity, transpose, adjoint)
                C = kron(opa(dA), opb(dB))
                @test C isa S{ET,Int32}
                @test Array(check_structure(C)) ≈ kron(Array(opa(A)), Array(opb(B)))
            end
            huge = gpu_sparse(AT, GPUSparseMatrixCSC, spzeros(ET, 2^32, 0))
            @test_throws ArgumentError kron(huge, huge)
        end

        @testset "vector $ET" for ET in eltypes
            x = SparseVector{ET,Int32}(sprand_nozeros(ET, 30, 0.4))
            nonzeros(x)[1] = zero(ET)
            dx = gpu_sparse(AT, x)
            @test same_sparse(dropzeros(dx), dropzeros(x))
            @test same_sparse(dropzeros!(copy(dx)), dropzeros(x))
            B = fkeep!((i, v) -> isodd(i), copy(dx))
            @test same_sparse(B, fkeep!((i, v) -> isodd(i), copy(x)))
        end
    end
end

function sparse_slicing(AT, eltypes)
    @testset "slicing" begin
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in eltypes
            A = sprand_awkward(ET, 9, 8; Ti=Int32)
            dA = gpu_sparse(AT, S, A)
            for (I, J) in ((2:5, 1:3:8), (:, 2:4), (3:3, :), (1:0, :), (9:-1:9, 2:2), (2:-1:2, 3:-5:3))
                B = dA[I, J]
                @test B isa S{ET,Int32}
                check_structure(B)
                @test same_sparse(B, A[I, J])
            end
            for (I, J) in ((:, 3), (4, :), (2:6, 2), (1, 2:2:8), (3, :))
                x = dA[I, J]
                @test x isa GPUSparseVector{ET,Int32}
                check_structure(x)
                @test same_sparse(x, A[I, J])
            end
            @test_throws BoundsError dA[1:10, :]
            @test_throws BoundsError dA[:, 9]
            @test_throws ArgumentError dA[5:-1:1, :]
        end
        @testset "vector $ET" for ET in eltypes
            x = SparseVector{ET,Int32}(sprand_nozeros(ET, 30, 0.4))
            dx = gpu_sparse(AT, x)
            for I in (3:17, 1:4:30, 31:30, 3:-1:3)
                y = dx[I]
                @test y isa GPUSparseVector{ET,Int32}
                @test same_sparse(y, x[I])
            end
            @test_throws BoundsError dx[0:3]
        end
    end
end

function sparse_misc(AT, eltypes)
    @testset "dot, count and conversions" begin
        @testset "$ET" for ET in eltypes
            x = sprand_nozeros(ET, 30, 0.4)
            y = sprand_nozeros(ET, 30, 0.4)
            dx, dy = gpu_sparse(AT, x), gpu_sparse(AT, y)
            v = rand(ET, 30)
            @test dot(dx, dy) ≈ dot(x, y)
            @test dot(dx, AT(v)) ≈ dot(x, v)
            @test dot(AT(v), dx) ≈ dot(v, x)
            @test dot(gpu_sparse(AT, spzeros(ET, 30)), AT(v)) == zero(ET)
            @test_throws DimensionMismatch dot(dx, AT(rand(ET, 29)))
            A = sprand_awkward(ET, 30, 30)
            for S in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                w = rand(ET, 30)
                @test dot(AT(w), dA, AT(v)) ≈ dot(w, A, v)
                @test count(!iszero, dA) == count(!iszero, A)
                @test count(iszero, dA) == count(iszero, A)
                @test any(iszero, dA) == any(iszero, A)
                @test all(iszero, dA) == all(iszero, A)
                # (a copy in the same format)
                @test sparse(dA) isa S{ET}
                @test !Base.mightalias(sparse(dA), dA)
                @test same_sparse(sparse(dA), A)
                for op in (transpose, adjoint)
                    @test sparse(op(dA)) isa S{ET}
                    @test same_sparse(sparse(op(dA)), copy(op(A)))
                    @test sparse(op(dA); fmt=:coo) isa GPUSparseMatrixCOO{ET}
                end
                @test dot(dA, dA .+ dA) ≈ dot(A, A .+ A)
                @test_throws DimensionMismatch dot(dA, dA[1:2, 1:2])
                @test sparse(dA; fmt=:coo) isa GPUSparseMatrixCOO{ET}
                @test SparseVector(sparsevec(dA)) == vec(A)
            end
            @test Array(sum(dx; dims=1)) ≈ sum(x; dims=1)
            @test Vector(dx) == Vector(x)
            @test same_sparse(sparse(dx), x)
            # (which may give an element type the back-end does not support)
            if float(ET) in eltypes
                @test SparseVector(float(dx)) == float(x)
            end
            if complex(ET) in eltypes
                @test SparseVector(complex(dx)) == complex(x)
            end
            @test SparseVector(imag(dx)) == imag(x)
            @test SparseVector(real(dx)) == real(x)
        end
        @testset "Bool" begin
            A = sprand(Bool, 8, 9, 0.3)
            for S in sparse_matrix_formats
                dA = gpu_sparse(AT, S, A)
                @test count(dA) == count(A)
                @test any(dA) == any(A)
                @test all(dA) == all(A)
                @test !all(gpu_sparse(AT, S, sparse(trues(3, 3))) .& false)
                Q = A[1:8, 1:8]
                for W in (Symmetric, Hermitian, UpperTriangular, UnitLowerTriangular)
                    @test eltype(sparse(W(gpu_sparse(AT, S, Q)))) == Bool
                    @test Array(sparse(W(gpu_sparse(AT, S, Q)))) == W(Matrix(Q))
                end
            end
        end
    end
end

function sparse_spgemm(AT, eltypes)
    @testset "sparse × sparse" begin
        @testset "$S{$ET}" for S in sparse_matrix_formats, ET in eltypes
            A = sprand_awkward(ET, 8, 6; Ti=Int32)
            B = SparseMatrixCSC{ET,Int32}(sprand_nozeros(ET, 6, 7, 0.4))
            dA = gpu_sparse(AT, S, A)
            for S′ in sparse_matrix_formats
                dB = gpu_sparse(AT, S′, B)
                C = dA * dB
                @test C isa S{Base.promote_op(LinearAlgebra.matprod, ET, ET),Int32}
                check_structure(C)
                @test SparseMatrixCSC(C) ≈ A * B
            end
            dB = gpu_sparse(AT, S, B)
            @test SparseMatrixCSC(transpose(dB) * transpose(dA)) ≈ transpose(B) * transpose(A)
            @test SparseMatrixCSC(dA' * dA) ≈ A' * A
            Q = sprand_nozeros(ET, 6, 6, 0.4)
            dQ = gpu_sparse(AT, S, Q)
            @test SparseMatrixCSC(Symmetric(dQ) * dB) ≈ Symmetric(Matrix(Q)) * B
            if ET <: Complex
                @test SparseMatrixCSC(Hermitian(dQ, :L) * dB) ≈ Hermitian(Matrix(Q), :L) * B
            end
            @test nnz(dA * gpu_sparse(AT, S, spzeros(ET, Int32, 6, 3))) == 0
            @test size(gpu_sparse(AT, S, spzeros(ET, Int32, 0, 4)) * gpu_sparse(AT, S, spzeros(ET, Int32, 4, 2))) == (0, 2)
            @test_throws DimensionMismatch dA * dA

            # the sparse-output mul! takes the union of both structures
            if ET <: Union{AbstractFloat, Complex{<:AbstractFloat}}
                α, β = ET(2), ET(3)
                C = SparseMatrixCSC{ET,Int32}(sprand_nozeros(ET, 8, 7, 0.3))
                dC = gpu_sparse(AT, S, C)
                @test mul!(dC, dA, dB, α, β) === dC
                check_structure(dC)
                @test SparseMatrixCSC(dC) ≈ α * (A * B) + β * C
                # a destination with as many entries as the product, but elsewhere
                P = A * B
                D = copy(P)
                D.rowval .= mod1.(D.rowval .+ 1, 8)
                D = sparse(findnz(D)..., 8, 7)
                dD = gpu_sparse(AT, S, D)
                mul!(dD, dA, dB, true, true)
                @test SparseMatrixCSC(dD) ≈ P + D
                # with β = 0, the structure of the product
                dD = gpu_sparse(AT, S, SparseMatrixCSC{ET,Int32}(D))
                mul!(dD, dA, dB)
                @test SparseMatrixCSC(dD) ≈ P
                @test nnz(dD) == nnz(dA * dB)
            end
        end

        @testset "$T" for T in (Int, Bool)
            A = sprand(T, 6, 5, 0.5)
            B = sprand(T, 5, 4, 0.5)
            for S in sparse_matrix_formats
                @test SparseMatrixCSC(gpu_sparse(AT, S, A) * gpu_sparse(AT, S, B)) == A * B
            end
        end

        @testset "exp" begin
            # of an integer matrix (which gives Float64 values)
            if Float64 in eltypes
                A = sparse([1, 2], [1, 2], [1, 2], 2, 2)
                @test Array(exp(gpu_sparse(AT, GPUSparseMatrixCSR, A))) ≈ exp(Matrix{Float64}(A))
            end
            for ET in filter(T -> T <: Union{AbstractFloat, Complex{<:AbstractFloat}} &&
                                  real(T) != Float16, eltypes)
                for scale in (0.25, 4)
                    A = sprand(ET, 7, 7, 0.4) * real(ET)(scale)
                    for S in sparse_matrix_formats
                        E = exp(gpu_sparse(AT, S, A))
                        @test E isa S{ET}
                        @test Array(E) ≈ exp(Matrix(A)) rtol=1e-4
                    end
                end
            end
        end
    end
end

@kernel function sparse_lookup_kernel(out, A)
    i = @index(Global, Linear)
    out[i] = A[i, i]
end

# the composition of affine maps modulo a prime: associative but not commutative, and
# represented by an isbits integer that every back-end can handle
function compose_affine(x::UInt32, y::UInt32)
    a, b = x & 0xffff, x >> 16
    c, d = y & 0xffff, y >> 16
    ((a * c) % 251) | (((a * d + b) % 251) << 16)
end

# semantics that SparseArrays implements with scalar loops, and corner cases
function sparse_semantics(AT, eltypes)
    @testset "semantics" begin
        @testset "$S" for S in sparse_matrix_formats
            host = sparse(Float32[1 0 0; 2 0 0; 0 0 3])
            A = gpu_sparse(AT, S, host)
            v = gpu_sparse(AT, sparsevec([1, 3], Float32[2, 4], 3))
            dense_v = AT(Float32[2, 3, 4])

            # equality compares values, not stored zeros
            @test A == copy(A)
            @test A == AT(Array(host))
            @test AT(Array(host)) == A
            @test A != gpu_sparse(AT, S, sparse(Float32[1 0 0; 2 0 0; 0 0 4]))
            @test A == gpu_sparse(AT, S, SparseMatrixCSC(3, 3, [1, 3, 4, 5], [1, 2, 1, 3], Float32[1, 2, 0, 3]))
            # (also through wrappers)
            Dg = gpu_sparse(AT, S, sparse(Float32[1 0; 0 2]))
            @test Dg == transpose(Dg) && transpose(Dg) == Dg && Dg == Symmetric(Dg)
            @test transpose(Dg) == adjoint(Dg)
            @test A != transpose(A)

            # in-place broadcast
            B = copy(A)
            B .*= 2
            @test Array(B) == 2 .* Array(host)
            B .= B .+ A
            @test Array(B) == 3 .* Array(host)
            # (which only touches the values if the structure cannot change)
            vals = nonzeros(B)
            B .= B .* 2 .- B .* 1f0
            @test Array(B) == 3 .* Array(host)
            @test nonzeros(B) === vals
            B .= 0
            @test iszero(B) && nnz(B) == nnz(A)
            @test_throws ArgumentError fill!(B, 1)
            before = copy(A)
            @test_throws ArgumentError (A .= A .+ 1)
            @test A == before
            C = 2f0 .* gpu_sparse(AT, S, sparse(Float32[1 2 3; 0 0 0; 0 0 0])) .+
                3f0 .* gpu_sparse(AT, S, sparse(Float32[0 0 0; 4 0 5; 0 6 0]))
            @test Array(check_structure(C)) == Float32[2 4 6; 12 0 15; 0 18 0]

            # unsupported broadcasts fail instead of running on the host
            @test_throws ErrorException A .* v
            @test_throws ErrorException v .* A
            @test_throws ErrorException (A .= A .* v)
            @test A == before
            scalar = AT(fill(0f0))
            @test_throws ArgumentError A .+ scalar
            @test_throws ArgumentError v .+ scalar
            for shape in ((3, 3, 1), (3, 3, 2))
                @test_throws ArgumentError A .+ AT(zeros(Float32, shape))
                @test_throws DimensionMismatch (A .= A .+ AT(zeros(Float32, shape)))
            end
            @test Array(A .* dense_v) == Array(host) .* Float32[2, 3, 4]
            @test Array(dense_v .+ A) == Float32[2, 3, 4] .+ Array(host)
            row = gpu_sparse(AT, S, sparse(reshape(Float32[1, 0, 2], 1, 3)))
            @test_throws ArgumentError row .+ AT(Float32[2, 3])

            # lookup in kernels, and from the host
            out = AT(zeros(Float32, 3))
            sparse_lookup_kernel(get_backend(out))(out, A; ndrange=3)
            @test Array(out) == diag(host)
            @test Array(A[:]) == vec(Array(host))
            @test Array(A[2:5]) == vec(Array(host))[2:5]
            mask = Bool[true, false, true]
            for I in (mask, AT(mask))
                @test Array(A[I, I]) == Array(host)[mask, mask]
                @test Array(A[I, 1:2]) == Array(host)[mask, 1:2]
                @test Array(A[:, I]) == Array(host)[:, mask]
            end
            @test_throws BoundsError A[AT(trues(2)), AT(trues(3))]

            # lazy wrappers
            @test nnz(transpose(A)) == nnz(A)
            @test sum(transpose(A)) == sum(host)
            @test Array(sum(adjoint(A); dims=1)) == sum(adjoint(host); dims=1)
            @test Array(transpose(A)[1:2, 2:3]) == Array(transpose(host))[1:2, 2:3]
            @test SparseMatrixCSC(transpose(A)) == transpose(host)
            for wrap in (transpose, adjoint)
                @test Array(2 * wrap(A)) == 2 * wrap(Array(host))
                @test Array(wrap(A) * 2) == wrap(Array(host)) * 2
                @test Array(wrap(A) / 2) == wrap(Array(host)) / 2
                @test Array(wrap(A)^2) ≈ wrap(Array(host))^2
            end
            @test Array(Hermitian(A) * 2im) == Hermitian(Array(host)) * 2im
            @test Array(2im \ Hermitian(A)) ≈ 2im \ Hermitian(Array(host))
            for wrap in (transpose, adjoint, Symmetric, Hermitian), op in (+, -)
                @test Array(op(A, wrap(A))) == op(Array(host), wrap(Array(host)))
                @test Array(op(wrap(A), A)) == op(wrap(Array(host)), Array(host))
                @test Array(op(wrap(A), wrap(A))) == op(wrap(Array(host)), wrap(Array(host)))
            end
            for wrap in (Symmetric, Hermitian)
                @test sparse(wrap(A)) isa S
                @test Array(sparse(wrap(A))) == Array(wrap(host))
                @test SparseMatrixCSC(wrap(A)) == sparse(wrap(host))
                @test Array(wrap(A)) == Array(wrap(host))
                @test wrap{ComplexF32}(A) isa wrap{ComplexF32,<:S{ComplexF32}}
            end
            for wrap in (Symmetric, X -> Hermitian(X, :L), UpperTriangular, UnitLowerTriangular),
                D in sparse_matrix_formats

                B = D(wrap(A))
                @test B isa D{eltype(host)}
                check_structure(B)
                @test Array(B) == Array(wrap(host))
                @test nonzeros(B) !== nonzeros(A)
                @test D{ComplexF32,Int32}(wrap(A)) isa D{ComplexF32,Int32}
            end
            for wrap in (transpose, adjoint, Symmetric, Hermitian)
                C = 2 .* wrap(A)
                @test C isa S
                @test Array(check_structure(C)) == 2 .* wrap(Array(host))
                C = A .+ wrap(A)
                @test C isa S
                @test Array(check_structure(C)) == Array(host) .+ wrap(Array(host))
                @test Array(copyto!(AT(ones(Float32, 3, 3)), wrap(A))) == wrap(Array(host))
            end
            @test Array(kron(gpu_sparse(AT, S, sparse(Float32[1 2; Inf 4])), Diagonal(AT(Float32[0, 2])))) ==
                  kron(sparse(Float32[1 2; Inf 4]), Diagonal(Float32[0, 2]))
            for T in (UpperTriangular, UnitLowerTriangular), op in (identity, transpose)
                @test Array(T(op(A)) * dense_v) ≈ T(op(Array(host))) * Float32[2, 3, 4]
            end
            # (excluded entries are skipped, not multiplied by zero)
            for wrap in (Symmetric, Hermitian), uplo in (:U, :L)
                H = sparse(Float32[1 2; 4 3])
                @test Array(wrap(gpu_sparse(AT, S, H), uplo) * AT(Float32[Inf, 1])) ==
                      wrap(H, uplo) * Float32[Inf, 1]
            end

            # uniform scaling and diagonal matrices
            @test Array(one(A)) == Matrix{Float32}(I, 3, 3)
            @test Array(oneunit(A)) == Matrix{Float32}(I, 3, 3)
            for J in (I, 2.5f0 * I), op in (+, -)
                @test Array(op(A, J)) == op(Array(host), J)
                @test Array(op(J, A)) == op(J, Array(host))
                @test Array(op(transpose(A), J)) == op(transpose(Array(host)), J)
            end
            @test Array(A * 2I) == Array(host) * 2
            @test Array(2I * A) == 2 * Array(host)
            D = Diagonal(AT(Float32[2, 3, 4]))
            Dh = Diagonal(Float32[2, 3, 4])
            for op in (+, -)
                @test Array(op(A, D)) == op(Array(host), Dh)
                @test Array(op(D, A)) == op(Dh, Array(host))
            end
            @test Array(A * D) == Array(host) * Dh
            @test Array(D * A) == Dh * Array(host)
            @test (A * D) isa S
            B = copy(A)
            @test rmul!(B, D) === B
            @test Array(B) == Array(host) * Dh
            @test lmul!(D, B) === B
            @test Array(B) == Dh * Array(host) * Dh
            @test rmul!(B, 2f0) === B && lmul!(3f0, B) === B
            @test Array(B) == 6 .* (Dh * Array(host) * Dh)
            @test_throws DimensionMismatch A * Diagonal(AT(Float32[1, 2]))
            R = gpu_sparse(AT, S, sparse(Float32[1 2 3; 4 5 6]))
            # (before Julia 1.14, SparseArrays adds `I` to rectangular matrices)
            hostR = sparse(Float32[1 2 3; 4 5 6])
            for f in (x -> x + I, x -> I + x, x -> x - I, x -> I - x),
                (gpu, cpu) in ((R, hostR), (transpose(R), sparse(transpose(hostR))))
                if VERSION >= v"1.14.0-"
                    @test_throws DimensionMismatch f(cpu)
                    @test_throws DimensionMismatch f(gpu)
                else
                    @test Array(f(gpu)) == Array(f(cpu))
                end
            end
            @test_throws DimensionMismatch R + Diagonal(AT(Float32[1, 2]))
            @test_throws DimensionMismatch Diagonal(AT(Float32[1, 2])) - R
            @test_throws DimensionMismatch one(R)

            # concatenation
            host2 = sparse(Float32[0 1 0; 0 0 5; 6 0 0])
            A2 = gpu_sparse(AT, S, host2)
            for f in (hcat, vcat)
                C = f(A, A2, transpose(A))
                @test C isa S
                @test Array(check_structure(C)) == f(Array(host), Array(host2), transpose(Array(host)))
                @test Array(f(A, gpu_sparse(AT, GPUSparseMatrixCOO, host2))) == f(Array(host), Array(host2))
            end
            @test_throws DimensionMismatch hcat(A, gpu_sparse(AT, S, sparse(ones(Float32, 2, 2))))
            x = gpu_sparse(AT, sparsevec([2], Float32[3], 3))
            @test Array(vcat(v, x)) == vcat(Array(v), Array(x))
            @test Array(hcat(v, x)) == hcat(Array(v), Array(x))
            @test_throws ArgumentError blockdiag(A, A)

            # norms are scaled, and negative orders see the implicit zeros
            for val in (1f30, 1f-30)
                @test norm(gpu_sparse(AT, S, sparse([1], [1], [val], 1, 1))) ≈ val
            end
            @test norm(A, -Inf) == 0
            @test norm(gpu_sparse(AT, S, sparse(Float32[1 2; 3 4])), -Inf) == 1
            N = gpu_sparse(AT, S, sparse(Float32[NaN 0; 0 1]))
            @test isnan(norm(N, -1))

            # dot products check their dimensions
            x = AT(Float32[1, 2, 3])
            @test dot(x, A, x) ≈ dot(Float32[1, 2, 3], host, Float32[1, 2, 3])
            @test_throws DimensionMismatch dot(AT(Float32[1, 2]), A, x)
            @test_throws DimensionMismatch dot(x, A, AT(Float32[1, 2]))

            # the trace is accumulated in the element type
            T32 = gpu_sparse(AT, S, sparse(Int32[typemax(Int32) 0; 0 typemax(Int32)]))
            @test tr(T32) === tr(sparse(Int32[typemax(Int32) 0; 0 typemax(Int32)]))
        end

        @testset "mutation" begin
            # a view cannot be resized, so structural mutation fails before changing
            # anything
            p = AT([1, 2, 3]); i = AT([1, 2]); v = AT(Float32[1, 7, 0, 9])
            A = GPUSparseMatrixCSC(p, i, view(v, 1:2:4), (2, 2))
            before = (Array(p), Array(i), Array(v))
            @test_throws ArgumentError dropzeros!(A)
            @test (Array(p), Array(i), Array(v)) == before
            src = GPUSparseMatrixCSC(AT([1, 2, 2]), AT([1]), AT(Float32[1]), (2, 2))
            @test_throws ArgumentError copyto!(A, src)
            @test (Array(p), Array(i), Array(v)) == before
            # values can still be updated through a view
            A .*= 2
            @test Array(v) == [2., 7., 0., 9.]

            # narrowing values is checked (the error depends on the back-end)
            x = GPUSparseVector(AT(Int32[1]), AT(Int64[300]), 2)
            @test_throws Exception Array(nonzeros(GPUSparseVector{Int8,Int32}(x)))
            dest = GPUSparseVector(AT(Int32[1]), AT(Int8[1]), 2)
            @test_throws Exception Array(nonzeros(dest .= 300 .* dest))

            # copies do not share anything
            A = gpu_sparse(AT, GPUSparseMatrixCSR, sparse(Float32[1 0; 2 3]))
            B = deepcopy(A)
            @test B == A && !Base.mightalias(A, B)
            io = IOBuffer()
            serialize(io, A)
            @test deserialize(seekstart(io)) == A

            # aliasing is detected through the buffers
            A = gpu_sparse(AT, GPUSparseMatrixCSC, sparse(Float32[1 0; 2 3]))
            B = GPUSparseMatrixCSC(A.colPtr, A.rowVal, copy(A.nzVal), size(A))
            @test Base.mightalias(A, B)
            @test !Base.mightalias(A, copy(A))
            copyto!(B, A .* 2)
            @test Array(B) == 2 .* Array(A)
            # densifying into a buffer of the source
            w = AT(Float32[2, 3])
            x = GPUSparseVector(AT([1, 2]), w, 2)
            copyto!(w, x)
            @test Array(w) == [2, 3]
            # and into a view
            dest = AT(zeros(Float32, 4))
            copyto!(view(dest, 1:2:4), GPUSparseVector(AT([2]), AT(Float32[5]), 2))
            @test Array(dest) == [0, 0, 5, 0]
        end

        @testset "triangular matrices without entries" begin
            # (these don't need a vendor library)
            b = Float32[1, 2, 3]
            X = Float32[1 2; 3 4; 5 6]
            for S in sparse_matrix_formats, op in (identity, transpose, adjoint)
                Z = gpu_sparse(AT, S, spzeros(Float32, 3, 3))
                for W in (UnitUpperTriangular, UnitLowerTriangular)
                    @test Array(W(op(Z)) \ AT(b)) == b
                    @test Array(ldiv!(W(op(Z)), AT(b))) == b
                    @test Array(W(op(Z)) \ AT(X)) == X
                    @test Array(W(op(Z)) \ transpose(AT(permutedims(X)))) == X
                end
                # the entry where SparseArrays starts substituting
                @test_throws SingularException(3) UpperTriangular(op(Z)) \ AT(b)
                @test_throws SingularException(1) LowerTriangular(op(Z)) \ AT(b)
                @test_throws SingularException(3) UpperTriangular(op(Z)) \ AT(X)
            end
        end

        @testset "special values" begin
            # both triangles are summed before the result is scaled and rounded
            for S in sparse_matrix_formats, wrap in (Symmetric, Hermitian)
                if Float16 in eltypes
                    A = wrap(gpu_sparse(AT, S, sparse(Float16[60000 0; -60000 60000])), :L)
                    X = AT(Float16[2 2; 2 2])
                    @test Array(A * view(X, :, 1)) == Float16[0, 0]
                    @test Array(A * X) == Array(X * A) == zeros(Float16, 2, 2)
                end
                E = wrap(gpu_sparse(AT, S, sparse(Float32[1 0; 0 1])))
                @test Array(mul!(AT(Float32[NaN, NaN]), E, AT(Float32[1, 1]), Inf32, 0)) == [Inf, Inf]
            end
            # only the stored entries of a sparse vector select columns of a dense matrix
            D = Float32[Inf 1; NaN 2]
            for (x, ref) in (sparsevec([2], Float32[2], 2) => Float32[2, 4],
                             sparsevec(Int[], Float32[], 2) => Float32[0, 0])
                @test Array(AT(D) * gpu_sparse(AT, x)) == ref
                @test Array(transpose(AT(permutedims(D))) * gpu_sparse(AT, x)) == ref
            end
            @test all(isnan, Array(AT(D) * gpu_sparse(AT, SparseVector(2, [1], Float32[0]))))
        end

        @testset "dense destination" begin
            H = sparse(Float32[1 2; 0 4])
            for S in sparse_matrix_formats, op in (identity, transpose)
                A = gpu_sparse(AT, S, H)
                C = AT(Float32[NaN 1; 1 1])
                @test Array(mul!(C, op(A), A)) == op(H) * H
                @test Array(mul!(C, op(A), A, 2, 3)) == 5 * op(H) * H
                @test Array(mul!(C, A, A, 0, 1)) == 5 * op(H) * H
            end
        end

        @testset "index types" begin
            # unsigned indices (the diagonal offsets are negative below the diagonal)
            U = GPUSparseMatrixCSR(AT(UInt32[1, 1, 2]), AT(UInt32[1]), AT(Float32[3]), (2, 2))
            @test nnz(triu(U)) == 0 && nnz(tril(U)) == 1
            @test !istriu(U) && istril(U)
            # (empty slices)
            @test Array(sum(x -> x + 1, U; dims=2)) == [2; 5;;]
            @test Array(sum(x -> x + 1, GPUSparseMatrixCSC(U); dims=1)) == [5 2]
            # the largest index is a valid coordinate
            x = GPUSparseVector(AT(Int8[127]), AT(Float32[2]), 127)
            y = x .+ x
            @test nnz(y) == 1
            @test Array(y)[end] == 4
            @test Array(GPUArrays.compress(AT(Int8[127]), 127))[end] == 2
            # dimensions and entries must fit the index type
            coo = GPUSparseMatrixCOO(AT(Int64[]), AT(Int64[]), AT(Float32[]), (2^32, 1))
            @test_throws ArgumentError GPUSparseMatrixCSR{Float32,Int32}(coo)
            @test_throws ArgumentError GPUSparseMatrixCSC{Float32,Int32}(transpose(coo))
            @test_throws ArgumentError GPUSparseMatrixCSR{Float32,Int8}(Diagonal(AT(ones(Float32, 127))))
            D = GPUSparseMatrixCSR{Float32,Int8}(Diagonal(AT(zeros(Float32, 126))))
            @test nnz(D) == 126 && size(D) == (126, 126) && iszero(D)
            # mixed-width inputs are promoted
            A = GPUSparseMatrixCSR(AT(Int32[1, 2, 3]), AT(Int32[1, 2]), AT(Float32[1, 2]), (2, 2))
            B = GPUSparseMatrixCSR(AT(Int64[1, 2, 3]), AT(Int64[2, 1]), AT(Float32[1, 2]), (2, 2))
            @test SparseArrays.indtype(A .+ B) == Int64
            @test SparseArrays.indtype(A * B) == Int64
            @test Array(A * B) == Array(A) * Array(B)
            # Int32 dimensions
            @test Array(sparse(AT(Int32[1]), AT(Int32[1]), AT(Float32[2]), Int32(1), Int32(1))) == reshape(Float32[2], 1, 1)
        end

        @testset "deprecated assignment to fields" begin
            A = gpu_sparse(AT, GPUSparseMatrixCSR, sparse(Float32[1 0; 2 3]))
            vals = nonzeros(A)
            A.nzVal = AT(Float32[4, 5, 6])
            @test nonzeros(A) === vals
            @test Array(A) == Float32[4 0; 5 6]
            @test_throws ArgumentError A.dims = (1, 1)
            # (one buffer at a time cannot change the number of entries)
            @test_throws ArgumentError A.nzVal = AT(Float32[1])
            @test Array(A) == Float32[4 0; 5 6]
        end

        @testset "column views" begin
            A = GPUSparseMatrixCSC(AT(Int32[1, 3, 3, 4]), AT(Int32[1, 3, 2]), AT(Float32[2, 4, 6]), (3, 3))
            @allowscalar for j in 1:3
                column = view(A, :, j)
                @test nnz(column) == (j == 1 ? 2 : j == 2 ? 0 : 1)
                @test Array(nonzeros(column)) == Array(nonzeros(A))[nzrange(A, j)]
                @test Array(rowvals(column)) == Array(rowvals(A))[nzrange(A, j)]
            end
        end

        @testset "assembly order" begin
            I = AT(Int32[2, 1, 2, 1, 2, 1])
            V = AT(UInt32[2 | (3 << 16), 4 | (5 << 16), 6 | (7 << 16),
                          8 | (9 << 16), 10 | (11 << 16), 12 | (13 << 16)])
            x = sparsevec(I, V, 3, compose_affine)
            @test Array(x) == Array(sparsevec(Array(I), Array(V), 3, compose_affine))
        end

        @testset "deprecated names" begin
            A = gpu_sparse(AT, GPUSparseMatrixCSR, sparse(Int32[1, 2], Int32[1, 2], Float32[1, 1]))
            @test A isa GPUArrays.AbstractGPUSparseMatrixCSR
            @test A isa GPUArrays.AbstractGPUSparseMatrixCSR{Float32,Int32}
        end
    end
end

# compressed matrices whose pointers are wider than their indices
function sparse_pointers(AT, eltypes)
    ET = first(filter(isrealfloattype, eltypes))
    compressed = (GPUSparseMatrixCSR, GPUSparseMatrixCSC)
    pointers(A) = A isa GPUSparseMatrixCSR ? A.rowPtr : A.colPtr
    function widened(S, A)
        dA = gpu_sparse(AT, S, A)
        return S(AT(Int64.(Array(pointers(dA)))), S === GPUSparseMatrixCSR ? dA.colVal : dA.rowVal,
                 nonzeros(dA), size(dA))
    end
    # a matrix of the expected types, with the elements of `ref`
    function matches(A, ref, Tp, Ti)
        A isa Union{compressed...} || return false
        check_structure(A)
        return eltype(pointers(A)) == Tp && SparseArrays.indtype(A) == Ti && size(A) == size(ref) &&
               Array(A) ≈ Array(ref)
    end

    @testset "pointer types" begin
        # A small matrix can have more entries than an Int8 counts, so with these indices any
        # pointers or entry numbers that are truncated give wrong results.
        @testset "$S{$Ti}" for S in compressed, Ti in (Int32, Int8)
            n = 20
            H = SparseMatrixCSC{ET,Ti}(sprand_nozeros(ET, n, n, 0.1))
            F = SparseMatrixCSC{ET,Int32}(sprand_nozeros(ET, n, n, 0.6))
            F[2, :] .= 0
            dropzeros!(F)
            @assert nnz(F) > typemax(Int8)
            A = widened(S, F)
            if Ti != Int32
                inds = AT(Ti.(Array(GPUArrays.compressed_ind(A))))
                A = S(pointers(A), inds, nonzeros(A), size(A))
            end
            B = gpu_sparse(AT, S, H)
            C = gpu_sparse(AT, GPUSparseMatrixCOO, H)
            wide(M, ref) = matches(M, ref, Int64, Ti)
            @test wide(A, F)
            @test matches(B, H, Ti, Ti)

            # conversions. A SparseMatrixCSC has a single index type.
            @test SparseMatrixCSC(A) == F
            @test SparseMatrixCSC(A) isa SparseMatrixCSC{ET,Int64}
            @test Array(copyto!(AT(zeros(ET, n, n)), A)) == Array(AT(A)) == Array(F)
            @test all(wide(S′(A), F) for S′ in compressed)
            @test all(wide(convert(S′, A), F) for S′ in compressed)
            @test all(wide(S′(transpose(A)), transpose(F)) for S′ in compressed)
            if ET !== Float32
                @test wide(S{Float32}(A), Float32.(F))
            end
            @test matches(S{ET,Int32}(A), F, Int32, Int32)
            @test matches(S{ET,Int32}(transpose(A)), transpose(F), Int32, Int32)
            @test matches(similar(A, ET, Int32) .= A, F, Int32, Int32)
            @test convert(typeof(A), S{ET,Int32}(A)) isa typeof(A)
            @test Array.(findnz(A)) == findnz(F)
            if Ti == Int32
                @test SparseMatrixCSC(GPUSparseMatrixCOO(A)) == F
            else
                # the entries do not fit, which must be an error
                @test_throws ArgumentError S{ET,Ti}(A)
                @test_throws ArgumentError S{ET,Ti}(transpose(A))
                @test_throws ArgumentError similar(A, ET, Ti)
                @test_throws ArgumentError GPUSparseMatrixCOO(A)
                @test_throws ArgumentError copyto!(copy(B), A)
            end

            # the pointer type is kept with the structure
            hA = adapt(Array, A)
            @test eltype(pointers(hA)) == Int64 && SparseArrays.indtype(hA) == Ti
            @test wide(adapt(AT, hA), F)
            @test wide(copy(A), F)
            @test wide(deepcopy(A), F)
            @test wide(copyto!(similar(A), A), F)
            for B in (spzeros(ET, Int32, n, n), spzeros(ET, Int64, n, n))
                @test copyto!(B, A) === B
                @test B == F
            end
            if S === GPUSparseMatrixCSC
                @test wide(copyto!(widened(S, H), F), F)
                D = copy(A)
                @test copyto!(D, H) === D
                @test wide(D, H)
                Ti == Int32 || @test_throws ArgumentError copyto!(copy(B), F)
            end
            @test wide(similar(A, ET) .= A, F)
            @test wide(complex(A), F) && wide(float(A), F)
            io = IOBuffer()
            serialize(io, A)
            @test wide(deserialize(seekstart(io)), F)
            @test occursin("$(nnz(F)) stored entries", sprint(show, MIME"text/plain"(), A))

            # broadcasts, also with operands that have other types and formats
            @test wide(2 .* A, 2 .* F)
            @test wide(-A, -F)
            @test wide(A .+ A, 2 .* F)
            other = S === GPUSparseMatrixCSR ? GPUSparseMatrixCSC : GPUSparseMatrixCSR
            for D in (B, C, widened(S, H), gpu_sparse(AT, other, H))
                @test wide(A .+ D, F + H)
                @test wide(A .* D, F .* H)
                if D isa GPUSparseMatrixCOO
                    Ti == Int32 && @test Array(D .+ A) ≈ Array(F + H)
                else
                    @test matches(D .- A, H - F, Int64, Ti)
                end
            end
            @test matches(A .+ gpu_sparse(AT, S, SparseMatrixCSC{ET,Int64}(H)), F + H, Int64, Int64)
            # (kernels with four arguments of different types)
            L = gpu_sparse(AT, S, SparseMatrixCSC{ET,Int64}(H))
            @test matches(A .+ L .+ B .* ET(2), F + 3H, Int64, Int64)
            @test matches(A .* ET(2) .+ L .* 3, 2F + 3H, Int64, Int64)
            @test Array(A .+ AT(Matrix(H))) ≈ Array(F + H)
            @test Array(A .+ one(ET)) ≈ Array(F) .+ one(ET)
            dest = copy(A)
            dest .= dest .+ B
            @test wide(dest, F + H)
            @test wide(rmul!(copy(A), ET(2)), 2F)
            @test A == copy(A) && A != 2 .* A

            # reductions
            @test sum(A) ≈ sum(F)
            @test Array(sum(A; dims=1)) ≈ sum(F; dims=1)
            @test Array(sum(A; dims=2)) ≈ sum(F; dims=2)
            @test opnorm(A, 1) ≈ opnorm(F, 1)

            # products
            x, X = rand(ET, n), rand(ET, n, 3)
            for op in (identity, transpose, adjoint)
                @test Array(op(A) * AT(x)) ≈ op(F) * x
                @test Array(op(A) * AT(X)) ≈ op(F) * X
                @test Array(AT(permutedims(X)) * op(A)) ≈ permutedims(X) * op(F)
            end
            @test Array(Symmetric(A) * AT(x)) ≈ Symmetric(F) * x
            @test wide(A * A, F * F)
            @test wide(A * B, F * H)
            @test wide(B * A, H * F)
            @test wide(A * C, F * H)
            @test wide(A * A', F * F')
            Z = gpu_sparse(AT, S, SparseMatrixCSC{ET,Ti}(spzeros(ET, n, n)))
            @test matches(Z * A, spzeros(n, n), Int64, Ti)
            @test wide(mul!(copy(A), A, B, ET(2), ET(3)), 2 * (F * H) + 3F)
            @test wide(A * Diagonal(AT(x)), F * Diagonal(x))
            Ti == Int32 && @test wide(kron(A, B), kron(F, H)) && wide(kron(B, A), kron(H, F))

            # structure
            @test wide(triu(A), triu(F)) && wide(tril(A, -1), tril(F, -1))
            @test wide(fkeep!((i, j, v) -> i != j, copy(A)), F - Diagonal(F))
            @test wide(dropzeros(A), F)
            @test Array(diag(A)) == diag(F) && tr(A) ≈ tr(F)
            @test wide(copy(transpose(A)), transpose(F)) && wide(copy(A'), F')
            @test wide(A + I, F + I)
            @test wide(A[1:n, 2:n], F[1:n, 2:n])
            @test wide(A[:, trues(n)], F)
            for (cat, dim) in ((hcat, 2), (vcat, 1))
                @test wide(cat(A, A), cat(F, F))
                @test wide(cat(B, A), cat(H, F))
            end
            if Ti == Int32
                @test wide(reshape(A, 2n, n ÷ 2), reshape(F, 2n, n ÷ 2))
                @test SparseVector(vec(A)) == vec(F)
            end
        end
    end
end

# the generic implementations, which back-ends with vendor libraries do not reach through
# the LinearAlgebra interface
function sparse_generic(AT, eltypes)
    @testset "generic implementations" begin
        ET = first(filter(isrealfloattype, eltypes))
        A = sprand_awkward(ET, 6, 7)
        B = sprand_awkward(ET, 7, 5)
        x = rand(ET, 7)
        X = rand(ET, 7, 4)
        Y = rand(ET, 4, 7)
        @testset "$S" for S in sparse_matrix_formats
            dA = gpu_sparse(AT, S, A)
            dB = gpu_sparse(AT, S, B)
            for t in ('N', 'T', 'C')
                y = AT(rand(ET, t == 'N' ? 6 : 7))
                y0 = Array(y)
                GPUArrays.generic_spmv!(y, t, dA, AT(t == 'N' ? x : x[1:6]), ET(2), ET(3))
                @test Array(y) ≈ 2 * LinearAlgebra.wrap(A, t) * (t == 'N' ? x : x[1:6]) + 3 * y0
                C = AT(rand(ET, t == 'N' ? 6 : 7, 4))
                D = Array(C)
                GPUArrays.generic_spmm!(C, t, 'N', dA, AT(t == 'N' ? X : X[1:6, :]), ET(2), ET(3))
                @test Array(C) ≈ 2 * LinearAlgebra.wrap(A, t) * (t == 'N' ? X : X[1:6, :]) + 3 * D
                C = AT(rand(ET, 4, t == 'N' ? 7 : 6))
                D = Array(C)
                GPUArrays.generic_spmm!(C, 'N', t, AT(t == 'N' ? Y[:, 1:6] : Y), dA, ET(2), ET(3))
                @test Array(C) ≈ 2 * (t == 'N' ? Y[:, 1:6] : Y) * LinearAlgebra.wrap(A, t) + 3 * D
            end
            for t in ('S', 's', 'H', 'h')
                Q = A[1:6, 1:6]
                dQ = gpu_sparse(AT, S, Q)
                y = AT(zeros(ET, 6))
                GPUArrays.generic_spmv!(y, t, dQ, AT(x[1:6]), ET(1), ET(0))
                @test Array(y) ≈ LinearAlgebra.wrap(Q, t) * x[1:6]
            end
            # a zero α does not read the operands, a zero β does not read the destination
            N = gpu_sparse(AT, S, sparse(ET[Inf 1; 0 NaN]))
            u, U = AT(ET[1, 1]), AT(ET[1 1; 1 1])
            @test Array(mul!(copy(u), N, u, ET(0), ET(2))) == ET[2, 2]
            @test Array(mul!(copy(U), N, U, ET(0), ET(2))) == ET[2 2; 2 2]
            @test Array(mul!(copy(U), U, N, ET(0), ET(2))) == ET[2 2; 2 2]
            @test nnz(mul!(copy(N), N, N, ET(0), ET(0))) == 0
            @test_throws DimensionMismatch mul!(copy(N), dA, dB)
            dC = GPUArrays.generic_spgemm(dA, dB)
            @test dC isa S
            @test Array(check_structure(dC)) ≈ Array(A * B)
            dC = gpu_sparse(AT, S, sprand_awkward(ET, 6, 5))
            C = SparseMatrixCSC(dC)
            mul!(dC, dA, dB, ET(2), ET(3))
            @test Array(check_structure(dC)) ≈ 2 * Array(A * B) + 3 * Array(C)
        end
    end
end
