# What only back-ends with a vendor library use: the caches of sparse matrices, and triangular
# solves. The methods are for element types that no other test uses this way, as the workers run
# several tests.

using GPUArrays, LinearAlgebra
using JLArrays.JLKernels: KI
using JLArrays: Adapt

mutable struct TestCache
    resets::Int
end
const T = Complex{Int8}
GPUArrays.sparse_cache(::Type{<:JLVector{T}}) = TestCache(0)
GPUArrays.reset_sparse_cache!(c::TestCache) = (c.resets += 1; c)

@testset "cache $S" for S in (JLSparseMatrixCSR, JLSparseMatrixCSC, JLSparseMatrixCOO)
    H = sparse(T[1 2; 0 3])
    A = S(H)
    cache = GPUArrays.sparse_cache(A)
    @test cache isa TestCache
    @test GPUArrays.sparse_cache(S(sparse(Float32[1 2; 0 3]))) === nothing

    # every matrix has its own
    for B in (copy(A), similar(A), similar(A, T, (2, 2)), sparse(A), deepcopy(A), A .+ A,
              copy(transpose(A)), JLSparseMatrixCSC(A), triu(A))
        @test GPUArrays.sparse_cache(B) isa TestCache && GPUArrays.sparse_cache(B) !== cache
    end

    # kernels get matrices without one
    @test isbits(KI.argconvert(JLBackend(), A))
    @test Array(A * jl(T[1, 1])) == H * T[1, 1]

    # adapting to the same storage changes nothing
    @test Adapt.adapt(JLArray, A) === A

    # changing the values keeps it, changing the structure resets it
    A .*= T(2)
    rmul!(A, T(1))
    nonzeros(A) .= T(1)
    @test cache.resets == 0
    for (n, change!) in enumerate((() -> dropzeros!(A), () -> copyto!(A, S(sparse(T[1 0; 2 3]))),
                                   () -> (A .= A .+ copy(transpose(A))), () -> mul!(A, copy(A), copy(A)),
                                   () -> GPUArrays.reset_sparse_cache!(A)))
        change!()
        @test cache.resets == n
    end
    @test GPUArrays.sparse_cache(A) === cache
end

@test GPUArrays.sparse_cache(JLSparseVector(sparsevec([1], T[1]))) === nothing

# an index type other than SparseArrays' default
GPUArrays.sparse_indtype(::Type{<:JLVector{T}}, ::Type{Ti}, n) where {Ti} =
    n <= typemax(Int32) ? Int32 : Ti
@testset "index type" begin
    v = jl(T[1, 2])
    i = jl([1, 2])
    for A in (sparse(jl(T[1 0; 2 3])), JLSparseMatrixCSR(jl(T[1 0; 2 3])), spdiagm(v),
              spdiagm(0 => v, 1 => v), sparse(i, i, v), sparsevec(i, v, 3), JLSparseMatrixCOO(Diagonal(v)))
        @test SparseArrays.indtype(GPUArrays.check_structure(A)) == Int32
    end
    @test SparseArrays.indtype(sparse(i, i, v, 2^40, 2)) == Int
    @test JLSparseMatrixCSR{T,Int}(jl(T[1 0; 2 3])) isa JLSparseMatrixCSR{T,Int}
end

# products, which only reach the hooks with contributions to compute
products = []
GPUArrays.sparse_mv!(tA, α, A::JLSparseMatrixCSR{ComplexF16}, x::JLVector{ComplexF16}, β, y) =
    (push!(products, (:mv, tA, α, β)); GPUArrays.generic_spmv!(y, tA, A, x, α, β))
GPUArrays.sparse_mm!(tA, tB, α, A::JLSparseMatrixCSR{ComplexF16}, B::JLMatrix{ComplexF16}, β, C) =
    (push!(products, (:mm, tA, tB, α, β)); GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β))
GPUArrays.sparse_mm!(tA, tB, α, A::JLMatrix{ComplexF16}, B::JLSparseMatrixCSR{ComplexF16}, β, C) =
    (push!(products, (:mm, tA, tB, α, β)); GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β))
GPUArrays.sparse_gemm(A::JLSparseMatrixCSR{ComplexF16}, B::JLSparseMatrixCSR{ComplexF16}) =
    (push!(products, (:gemm,)); GPUArrays.generic_spgemm(A, B))
@testset "products" begin
    H = ComplexF16[1 2im; 0 3]
    X = ComplexF16[1 1im; 2 1]
    A, dX = JLSparseMatrixCSR(sparse(H)), jl(X)
    called(f) = (empty!(products); f(); copy(products))
    @test called(() -> @test(Array(A * dX[:, 1]) == H * X[:, 1])) == [(:mv, 'N', true, false)]
    # (scalars are converted, and strong zeros kept)
    @test called(() -> mul!(dX[:, 1], A', dX[:, 1], 2, 1)) == [(:mv, 'C', ComplexF16(2), ComplexF16(1))]
    @test called(() -> @test(Array(Symmetric(A) * dX) == Symmetric(H) * X)) == [(:mm, 'S', 'N', true, false)]
    @test called(() -> @test(Array(dX' * transpose(A)) == X' * transpose(H))) == [(:mm, 'C', 'T', true, false)]
    @test called(() -> @test(Array(A * Hermitian(dX)) == H * Hermitian(X))) == [(:mm, 'N', 'N', true, false)]
    for C in (copy(A), copy(dX))
        @test called(() -> @test(Array(mul!(C, A', A)) == H' * H)) == [(:gemm,)]
    end
    @test called(() -> @test(Array(A * A') == H * H')) == [(:gemm,)]
    # nothing to compute
    Z = JLSparseMatrixCSR(spzeros(ComplexF16, 2, 2))
    @test called(() -> (A * Z; Z * dX; mul!(copy(dX), A, dX, 0, 1); mul!(copy(A), A, A, 0, 1))) == []
    @test called(() -> @test_throws(DimensionMismatch, A * jl(ones(ComplexF16, 3)))) == []
end

calls = []
function solve!(uplo, tA, diag, A, x, y)
    push!(calls, (uplo, tA, diag, typeof(x) <: JLArray && typeof(y) <: JLArray))
    op = tA == 'N' ? identity : tA == 'T' ? transpose : adjoint
    M = Matrix(op(uplo == 'U' ? triu(Array(A)) : tril(Array(A))))
    diag == 'U' && (M[diagind(M)] .= 1)
    copyto!(y, eltype(y).(ComplexF32.(M) \ ComplexF32.(Array(x))))
end
GPUArrays.sparse_sv!(uplo, tA, diag, A::JLSparseMatrixCSR{ComplexF16}, x, y) = solve!(uplo, tA, diag, A, x, y)
GPUArrays.sparse_sm!(uplo, tA, diag, A::JLSparseMatrixCSR{ComplexF16}, x, y) = solve!(uplo, tA, diag, A, x, y)

@testset "triangular solves" begin
    H = ComplexF16[2 1im 0; 1 4 2im; 0 1im 2]
    A = JLSparseMatrixCSR(sparse(H))
    x, X = ComplexF16[1, 2im, 3], ComplexF16[1 2; 3 4im; 5 6]
    for (W, uplo, diag) in ((UpperTriangular, 'U', 'N'), (UnitUpperTriangular, 'U', 'U'),
                            (LowerTriangular, 'L', 'N'), (UnitLowerTriangular, 'L', 'U')),
        (op, tA) in ((identity, 'N'), (transpose, 'T'), (adjoint, 'C'))
        ref = ComplexF32.(Matrix(W(op(H))))
        stored = op === identity ? uplo : uplo == 'U' ? 'L' : 'U'
        @test Array(W(op(A)) \ jl(x)) ≈ ref \ x
        @test Array(W(op(A)) \ jl(X)) ≈ ref \ X
        @test Array(ldiv!(W(op(A)), jl(x))) ≈ ref \ x
        # (wrapped right-hand sides and destinations)
        @test Array(W(op(A)) \ transpose(jl(permutedims(X)))) ≈ ref \ X
        Y = jl(permutedims(X))
        ldiv!(W(op(A)), transpose(Y))
        @test transpose(Array(Y)) ≈ ref \ X
        @test calls == fill((stored, tA, diag, true), 5)
        empty!(calls)
    end
    D = JLSparseMatrixCSR(sparse(Diagonal(ComplexF16[1, 2, 4])))
    ldiv!(LowerTriangular(D), jl(x))
    @test only(calls)[1] == 'L'
    @test_throws DimensionMismatch UpperTriangular(A) \ jl(ComplexF16[1, 2])
    # (no vendor library for this format)
    @test_throws "not supported" UpperTriangular(JLSparseMatrixCSC(sparse(H))) \ jl(x)
    # (or for these pointers, which are not part of the summary)
    C = JLSparseMatrixCSC(SparseMatrixCSC{ComplexF16,Int32}(H))
    wide = GPUArrays.GPUSparseMatrixCSC(jl(Int64.(Array(C.colPtr))), C.rowVal, nonzeros(C), size(C))
    @test_throws "Int64 pointers and Int32 indices" UpperTriangular(wide) \ jl(x)
    @test_throws "`GPUSparseMatrixCSC{ComplexF16,Int32}(A)`" UpperTriangular(wide) \ jl(x)
end
