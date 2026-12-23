# Sparse arrays with small matrices as elements. Transposing such an array transposes its
# elements too, but reading CSR buffers as those of a CSC matrix doesn't.

using GPUArrays, LinearAlgebra, StaticArrays
using JLArrays: JLArray

GPUArrays.allowscalar(false)

const formats = (JLSparseMatrixCSR, JLSparseMatrixCSC, JLSparseMatrixCOO)

block(m, n) = rand(SMatrix{m,n,ComplexF32,m*n})
blocks(size, m, n) = [block(m, n) for _ in CartesianIndices(size)]
function sprand_blocks(size, m, n)
    S = sprand(size..., 0.5)
    return SparseMatrixCSC(size..., S.colptr, S.rowval, blocks((nnz(S),), m, n))
end

# compare element by element: the norm of an array of blocks isn't supported on GPUs
same(a::AbstractArray, b::AbstractArray) =
    size(a) == size(b) && all(splat(isapprox), zip(Array(a), Array(b)))
same(a, b) = a ≈ b

# (LinearAlgebra on Julia 1.10 doesn't support a transposed operand with such elements)
matmul(A, B) = [sum(A[i, l] * B[l, j] for l in axes(A, 2)) for i in axes(A, 1), j in axes(B, 2)]

@testset "$S, $m×$n blocks" for S in formats, (m, n) in ((2, 2), (2, 3))
    H, K = sprand_blocks((4, 5), m, n), sprand_blocks((4, 5), m, n)
    A, B = S(H), S(K)
    D, E = Matrix(H), Matrix(K)

    @testset "conversions" begin
        @test SparseMatrixCSC(A) == H
        @test Array(A) == D
        @test sprint(show, A) == sprint(show, H)
        @test SparseMatrixCSC(permutedims(A)) == permutedims(H, (2, 1))
        for S′ in formats
            @test SparseMatrixCSC(S′(A)) == H
            @test SparseMatrixCSC(S′(transpose(A))) == copy(transpose(H))
            @test SparseMatrixCSC(S′(A')) == copy(H')
        end
        for op in (transpose, adjoint)
            @test SparseMatrixCSC(copy(op(A))) == copy(op(H))
            @test SparseMatrixCSC(op(A)) == copy(op(H))
            @test Array(op(A)) == op(D)
            @test Array(nonzeros(op(A))) == op.(Array(nonzeros(A)))
            @test op(A) == copy(op(A))
            @test Array(op(A)[2:4, 1:3]) == op(D)[2:4, 1:3]
            @test Array(diag(op(A), 1)) == [op(D)[i, i+1] for i in 1:3]
        end
    end

    @testset "products" begin
        x, z = blocks((5,), n, 2), blocks((4,), m, 2)
        X, Z = blocks((5, 3), n, 2), blocks((4, 3), m, 2)
        @test same(A * jl(x), D * x)
        @test same(A * jl(X), D * X)
        @test same(mul!(jl(z), A, jl(x), 2, 3f0), 2 .* (D * x) .+ 3 .* z)
        for op in (transpose, adjoint)
            @test same(op(A) * jl(z), op(D) * z)
            @test same(op(A) * jl(Z), op(D) * Z)
            @test same(op(jl(Z)) * A, op(Z) * D)
        end
        # numbers with blocks, and vectors
        @test same(A * jl(ones(Float32, 5)), D * ones(Float32, 5))
        N = sprand(Float32, 4, 5, 0.5)
        @test same(S(N) * jl(x), N * x)
        v = [rand(SVector{n,ComplexF32}) for _ in 1:5]
        w = [rand(SVector{m,ComplexF32}) for _ in 1:4]
        @test same(A * jl(v), D * v)
        @test same(A' * jl(w), D' * w)
        # sparse × sparse
        @test same(A * A', matmul(D, D'))
        @test same(A' * B, matmul(D', E))
        C = sprand_blocks((4, 4), m, m)
        @test same(mul!(S(C), A, B', 2, 3), 2 .* matmul(D, E') .+ 3 .* Matrix(C))
        @test dot(A, B) ≈ dot(H, K)
        @test dot(jl(w), A, jl(v)) ≈ dot(w, D, v)
        @test same(kron(A', S(sparse(ones(Float32, 2, 2)))), kron(D', ones(2, 2)))
    end

    @testset "broadcasts and reductions" begin
        @test same(A .+ B, D .+ E)
        @test same(2 .* A, 2 .* D)
        @test same(copy(A') .- B', D' .- E')
        @test same(A .+ jl(E), D .+ E)
        @test Array(A .== jl(D)) == trues(4, 5)
        @test A == copy(A) && A != B
        @test same(sum(A), sum(H))
        @test same(sum(A; dims=1), sum(D; dims=1))
        @test same(sum(A; dims=2), sum(D; dims=2))
        @test same(sum(A'; dims=1), sum(D'; dims=1))
        # (a matrix as large as its elements, which must not be broadcast over)
        G = sprand_blocks((m, n), m, n)
        ones_ = ones(Float32, m, n)
        f = (a, s) -> sum(a) + s
        @test same(f.(S(G), jl(ones_)), f.(Matrix(G), ones_))
    end

    m == n || continue
    @testset "square matrices" begin
        Q = sprand_blocks((4, 4), m, m)
        # `Q` can be empty, so add a block that is neither symmetric nor Hermitian
        Q[1, 1] = SMatrix{2,2,ComplexF32}(1+im, 3im, 2, 4)
        A = S(Q)
        for (M, symmetric, hermitian) in ((Q + copy(transpose(Q)), true, false),
                                          (Q + copy(Q'), false, true),
                                          (Q + permutedims(Q, (2, 1)), false, false))
            # (on Julia 1.11, SparseArrays doesn't transpose the blocks in these checks)
            @test issymmetric(S(M)) == symmetric
            @test ishermitian(S(M)) == hermitian
        end
        x = blocks((4,), m, 2)
        for W in (UpperTriangular, UnitLowerTriangular), op in (transpose, adjoint)
            @test same(W(op(A)) * jl(x), W(op(Matrix(Q))) * x)
        end
        # not implemented, and wrong if the blocks were treated like numbers
        X = blocks((4, 4), m, m)
        for W in (Symmetric, Hermitian)
            @test_throws ArgumentError W(A) * jl(x)
            @test_throws Exception W(A) * jl(X)
            @test_throws Exception W(jl(X)) * A
            @test_throws ArgumentError W(A) * A
            @test_throws ArgumentError Array(W(A))
        end
        for t in ('S', 's', 'H', 'h')
            @test_throws ArgumentError GPUArrays.generic_spmv!(jl(x), t, A, jl(copy(x)), true, false)
            @test_throws ArgumentError GPUArrays.generic_spmm!(jl(X), 'N', t, jl(copy(X)), A, true, false)
        end
    end
end

@testset "vectors" begin
    x = SparseVector(5, [1, 3], blocks((2,), 2, 2))
    y = SparseVector(5, [3, 4], blocks((2,), 2, 2))
    dx, dy = JLSparseVector(x), JLSparseVector(y)
    @test SparseVector(dx) == x
    @test same(dx + dy, Vector(x) + Vector(y))
    @test dot(dx, dy) ≈ dot(Vector(x), Vector(y))
    @test dot(dx, jl(Vector(y))) ≈ dot(Vector(x), Vector(y))
    H = sprand_blocks((5, 5), 2, 2)
    @test same(JLSparseMatrixCSR(H) * dx, Matrix(H) * Vector(x))
    @test same(jl(Matrix(H)) * dx, Matrix(H) * Vector(x))
    @test same(jl(Matrix(H))' * dx, Matrix(H)' * Vector(x))
end
