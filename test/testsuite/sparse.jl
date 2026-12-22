@testsuite "sparse" (AT, eltypes)->begin
    sparse_ATs = sparse_types(AT)
    # GPUArrays' sparse kernels depend on the element type only through its kind (back-ends'
    # own tests cover the conversions of their libraries, e.g. CUSPARSE's for ComplexF16)
    eltypes = representative_eltypes(eltypes)
    @testset "sparse_AT = $sparse_AT" for sparse_AT in sparse_ATs
        if sparse_AT <: AbstractSparseVector
            vector(sparse_AT, eltypes)
            vector_construction(sparse_AT, eltypes)
            broadcasting_vector(sparse_AT, eltypes)
            iszero_vector(sparse_AT, eltypes)
        elseif sparse_AT <: AbstractSparseMatrix
            matrix(sparse_AT, eltypes)
            matrix_construction(sparse_AT, eltypes)
            broadcasting_matrix(sparse_AT, eltypes)
            mapreduce_matrix(sparse_AT, eltypes)
            linalg(sparse_AT, eltypes)
            transpose_matrix(sparse_AT, eltypes)
            iszero_matrix(sparse_AT, eltypes)
       end
    end
end

using SparseArrays
using SparseArrays: nonzeroinds, nonzeros, rowvals

# `sprand`/`sprandn` can produce *stored* zeros: with a coarse element type like Float16,
# `rand` returns an exact zero about once every 2048 draws, so roughly one in 60 vectors
# here contains one. That's a valid sparse array, but CPU and GPU implementations
# legitimately disagree on what to do with it -- `x .* 1` drops stored zeros on the CPU
# while our kernels preserve the structure -- so the structural comparisons below fail at
# random. Keep the inputs canonical instead.
sprand_nozeros(args...) = dropzeros!(sprand(args...))
sprandn_nozeros(args...) = dropzeros!(sprandn(args...))

function vector(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "Sparse vector properties" begin
        @testset "$ET" for ET in eltypes
            m = 25
            n = 35
            k = 10
            p = 5
            blockdim = 5
            x   = sprand_nozeros(ET,m,0.2)
            d_x = AT(x)
            @test length(d_x) == m
            @test size(d_x)   == (m,)
            @test size(d_x,1) == m
            @test size(d_x,2) == 1
            @test ndims(d_x)  == 1
            dense_d_x  = dense_AT(x)
            dense_d_x2 = dense_AT(d_x)
            @allowscalar begin
                @test Array(d_x[:])        == x[:]
                @test d_x[firstindex(d_x)] == x[firstindex(x)]
                @test d_x[div(end, 2)]     == x[div(end, 2)]
                @test d_x[end]             == x[end]
                @test Array(d_x[firstindex(d_x):end]) == x[firstindex(x):end]
                @test Array(dense_d_x[firstindex(d_x):end]) == x[firstindex(x):end]
                @test Array(dense_d_x2[firstindex(d_x):end]) == x[firstindex(x):end]
            end
            @test_throws BoundsError d_x[firstindex(d_x) - 1]
            @test_throws BoundsError d_x[end + 1]
            @test nnz(d_x)    == nnz(x)
            @test Array(nonzeros(d_x)) == nonzeros(x)
            @test Array(nonzeroinds(d_x)) == nonzeroinds(x)
            @test Array(rowvals(d_x)) == nonzeroinds(x)
            @test nnz(d_x)    == length(nonzeros(d_x))
        end
    end
end

function vector_construction(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    for ET in eltypes
        m = 25
        n = 35
        k = 10
        p = 5
        blockdim = 5
        x = sprand_nozeros(ET, m, 0.2)
        d_x = AT(x)
        @test collect(d_x) == collect(x)
        @test similar(d_x) isa AT{ET}
        @test similar(d_x, Float32) isa AT{Float32}
    end
end

function matrix(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "Sparse matrix properties" begin
        @testset "$ET" for ET in eltypes
            m = 25
            n = 35
            k = 10
            p = 5
            blockdim = 5
            x    = sprand_nozeros(ET, m, 0.2)
            d_x  = AT(x)
            @test size(d_x) == (m, 1)
            x    = sprand_nozeros(ET, m, n, 0.2)
            d_x  = AT(x)
            d_tx = AT(transpose(x))
            d_ax = AT(adjoint(x))
            @test size(d_tx)   == (n, m)
            @test size(d_ax)   == (n, m)
            @test length(d_x)  == m*n
            @test size(d_x)    == (m, n)
            @test size(d_x, 1) == m
            @test size(d_x, 2) == n
            @test size(d_x, 3) == 1
            @test ndims(d_x)   == 2
            @allowscalar begin
                @test d_x[:, :]            == x[:, :]
                @test d_tx[:, :]           == transpose(x)[:, :]
                @test d_ax[:, :]           == adjoint(x)[:, :]
                @test d_x[(1, 1)]          == x[1, 1]
                @test d_x[firstindex(d_x)] == x[firstindex(x)]
                @test d_x[div(end, 2)]     == x[div(end, 2)]
                @test d_x[end]             == x[end]
                @test d_x[firstindex(d_x), firstindex(d_x)] == x[firstindex(x), firstindex(x)]
                @test d_x[div(end, 2), div(end, 2)]         == x[div(end, 2), div(end, 2)]
                @test d_x[end, end]        == x[end, end]
                for i in 1:size(x, 2)
                    @test Array(d_x[:, i]) == x[:, i]
                end
            end
            @test_throws BoundsError d_x[firstindex(d_x) - 1]
            @test_throws BoundsError d_x[end + 1]
            @test_throws BoundsError d_x[firstindex(d_x) - 1, firstindex(d_x) - 1]
            @test_throws BoundsError d_x[end + 1, end + 1]
            @test_throws BoundsError d_x[firstindex(d_x) - 1:end + 1, :]
            @test_throws BoundsError d_x[firstindex(d_x) - 1, :]
            @test_throws BoundsError d_x[end + 1, :]
            @test_throws BoundsError d_x[:, firstindex(d_x) - 1:end + 1]
            @test_throws BoundsError d_x[:, firstindex(d_x) - 1]
            @test_throws BoundsError d_x[:, end + 1]
            @test nnz(d_x)    == nnz(x)
            @test nnz(d_x)    == length(nonzeros(d_x))
            @test !issymmetric(d_x)
            @test !ishermitian(d_x)
            if AT <: Union{GPUArrays.AbstractGPUSparseMatrixCSC, GPUArrays.AbstractGPUSparseMatrixCSR}
                y = sprand_nozeros(ET, m, m, 0.2)
                for z in (y, y + transpose(y), y + adjoint(y), spzeros(ET, m, m))
                    d_z = AT(z)
                    @test issymmetric(d_z) == issymmetric(z)
                    @test ishermitian(d_z) == ishermitian(z)
                end
            end
        end
    end
end

function matrix_construction(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    for ET in eltypes
        m = 25
        n = 35
        k = 10
        p = 5
        blockdim = 5
        x = sprand_nozeros(ET, m, n, 0.2)
        d_x = AT(x)
        @test collect(d_x) == collect(x)
        @test sparse(d_x) isa AT{ET}
        @test sparse(d_x) !== d_x
        @test collect(sparse(d_x)) == collect(x)
        @test similar(d_x) isa AT{ET}
        @test similar(d_x, Float32) isa AT{Float32}
        @test similar(d_x, Float32, n, m) isa AT{Float32}
        @test similar(d_x, Float32, (n, m)) isa AT{Float32}
        @test similar(d_x, (3, 4)) isa AT{ET}
        @test size(similar(d_x, (3, 4))) == (3, 4)
    end
end

function broadcasting_vector(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "SparseVector broadcasting" begin
        @testset "$ET" for ET in eltypes
            m  = 64
            p  = 0.5
            x  = sprand_nozeros(ET, m, p)
            dx = AT(x)

            # zero-preserving
            y  = x  .* ET(1)
            dy = dx .* ET(1)
            @test dy isa AT{ET}
            @test collect(SparseArrays.nonzeroinds(dy)) == collect(SparseArrays.nonzeroinds(dx))
            @test collect(SparseArrays.nonzeroinds(dy)) == SparseArrays.nonzeroinds(y)
            @test collect(SparseArrays.nonzeros(dy))    == SparseArrays.nonzeros(y)
            @test y == SparseVector(dy)

            # not zero-preserving
            y  = x  .+ ET(1)
            dy = dx .+ ET(1)
            @test dy isa dense_AT{ET}
            hy = Array(dy)
            @test Array(y) == hy

            # involving something dense
            y  = x  .+ ones(ET, m)
            dy = dx .+ dense_AT(ones(ET, m))
            @test dy isa dense_AT{ET}
            @test Array(y) == Array(dy)

            # sparse to sparse
            dx = AT(x)
            y  = sprand_nozeros(ET, m, p)
            dy = AT(y)
            z  = x  .* y
            dz = dx .* dy
            @test dz isa AT{ET}
            @test z ≈ SparseVector(dz)

            # multiple inputs
            y  = sprand_nozeros(ET, m, p)
            w  = sprand_nozeros(ET, m, p)
            dy = AT(y)
            dx = AT(x)
            dw = AT(w)
            z  = @. x  * y  * w
            dz = @. dx * dy * dw
            @test dz isa AT{ET}
            @test z ≈ SparseVector(dz)

            y = sprand_nozeros(ET, m, p)
            w = sprand_nozeros(ET, m, p)
            dense_arr   = rand(ET, m)
            d_dense_arr = dense_AT(dense_arr)
            dy = AT(y)
            dw = AT(w)
            z  = @. x  * y  * w  * dense_arr
            dz = @. dx * dy * dw * d_dense_arr
            @test dz isa dense_AT{ET}
            @test Array(z) ≈ Array(dz)

            y  = sprand_nozeros(ET, m, p)
            dy = AT(y)
            dx = AT(x)
            z  = x  .* y  .* ET(2)
            dz = dx .* dy .* ET(2)
            @test dz isa AT{ET}
            @test z ≈ SparseVector(dz)

            # type-mismatching
            ## non-zero-preserving
            dx = AT(x)
            dy = dx .+ 1
            y  = x .+ 1
            @test dy isa dense_AT{promote_type(ET, Int)}
            @test Array(y) == Array(dy)
            ## zero-preserving
            dy = dx .* 1
            y  = x  .* 1
            @test dy isa AT{promote_type(ET, Int)}
            @test collect(SparseArrays.nonzeroinds(dy))  == collect(SparseArrays.nonzeroinds(dx))
            @test collect(SparseArrays.nonzeroinds(dy))  == SparseArrays.nonzeroinds(y)
            @test collect(SparseArrays.nonzeros(dy)) == SparseArrays.nonzeros(y)
            @test y == SparseVector(dy)

            # without stored entries
            x  = spzeros(ET, m)
            dx = AT(x)
            y  = sprand_nozeros(ET, m, p)
            dy = AT(y)
            @test SparseVector(dx .* ET(2)) == x .* ET(2)
            @test SparseVector(dx .* dy) == x .* y
            @test Array(dx .+ dy) == Array(x .+ y)
            @test length(AT(spzeros(ET, 0)) .* AT(spzeros(ET, 0))) == 0
        end
    end

    # several sparse arguments, long enough that host-side processing of the combined
    # structure (e.g. sorting it through scalar indexing) would be noticeable
    @testset "long vectors" begin
        ET = first(filter(isrealfloattype, eltypes))
        m  = 10^4
        x  = sprand_nozeros(ET, m, 0.1)
        y  = sprand_nozeros(ET, m, 0.1)
        dx = AT(x)
        dy = AT(y)
        dz = dx .* dy
        @test dz isa AT{ET}
        @test SparseVector(dz) == x .* y
        @test Array(dx .+ dy) == Array(x .+ y)
    end
end

function broadcasting_matrix(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "SparseMatrix broadcasting" begin
        @testset "$ET" for ET in eltypes
            m, n = 5, 6
            p   = 0.5
            x   = sprand_nozeros(ET, m, n, p)
            dx  = AT(x)
            # zero-preserving
            y  = x  .* ET(1)
            dy = dx .* ET(1)
            @test dy isa AT{ET}
            @test y == SparseMatrixCSC(dy)

            # not zero-preserving
            y  = x  .+ ET(1)
            dy = dx .+ ET(1)
            @test dy isa dense_AT{ET}
            hy = Array(dy)
            dense_y = Array(y)
            @test Array(y) == Array(dy)

            # involving something dense
            y  = x  .* ones(ET, m, n)
            dy = dx .* dense_AT(ones(ET, m, n))
            @test dy isa dense_AT{ET}
            @test Array(y) == Array(dy)

            # multiple inputs
            y  = sprand_nozeros(ET, m, n, p)
            dy = AT(y)
            z  = x  .* y  .* ET(2)
            dz = dx .* dy .* ET(2)
            @test dz isa AT{ET}
            @test z ≈ SparseMatrixCSC(dz)

            # multiple inputs
            w  = sprand_nozeros(ET, m, n, p)
            dw = AT(w)
            z  = x  .* y  .* w
            dz = dx .* dy .* dw
            @test dz isa AT{ET}
            @test z ≈ SparseMatrixCSC(dz)

            # create a matrix with nnz < leading_dim
            x = spdiagm(m, m, 2=>rand(ET, m - 2))
            dx = AT(x)
            y = ET(3) * x
            dy = ET(3) * dx
            @test y == SparseMatrixCSC(dy)

            x = spdiagm(m, m, -2=>rand(ET, m - 2))
            dx = AT(x)
            y = ET(3) * x
            dy = ET(3) * dx
            @test y == SparseMatrixCSC(dy)
        end
    end
end

# the result of a reduction on the host, whether it is a scalar or an array
reduced(x::Number) = x
reduced(x::AbstractArray) = Array(x)

function mapreduce_matrix(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "SparseMatrix mapreduce" begin
        @testset "$ET" for ET in eltypes
            m,n = 5,6
            p = 0.5
            x = sprand_nozeros(ET, m, n, p)
            dx = AT(x)

            # dim=:
            y  = sum(x)
            dy = sum(dx)
            @test y ≈ dy

            y  = mapreduce(abs, +, x)
            dy = mapreduce(abs, +, dx)
            @test y ≈ dy

            # dim=1
            y  = sum(x, dims=1)
            dy = sum(dx, dims=1)
            @test y ≈ Array(dy)

            y  = mapreduce(abs, +, x, dims=1)
            dy = mapreduce(abs, +, dx, dims=1)
            @test y ≈ Array(dy)

            # dim=2
            y = sum(x, dims=2)
            dy = sum(dx, dims=2)
            @test y ≈ Array(dy)

            y  = mapreduce(abs, +, x, dims=2)
            dy = mapreduce(abs, +, dx, dims=2)
            @test y ≈ Array(dy)
            if ET in (Float32, Float64)
                dy = mapreduce(abs, +, dx; init=zero(ET))
                y  = mapreduce(abs, +, x; init=zero(ET))
                @test y ≈ dy
            end

            # test with a matrix with fully empty rows
            x = zeros(ET, m, n)
            x[2, :] .= -one(ET)
            x[2, end] = -ET(16)
            dx = AT(sparse(x))
            y  = mapreduce(abs, max, x)
            dy = mapreduce(abs, max, dx)
            @test y ≈ dy

            # result shapes follow Base
            @test size(sum(dx; dims=1)) == (1, n)
            @test size(sum(dx; dims=2)) == (m, 1)

            # functions that don't preserve zeros, with operators other than `+`
            o = one(ET)
            x  = sprand_nozeros(ET, m, n, p)
            dx = AT(x)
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
            dy = AT(y)
            @test mapreduce(v -> v + o, +, dy) == mapreduce(v -> v + o, +, y)
            @test mapreduce(v -> v + o, *, dy) == mapreduce(v -> v + o, *, y)
            if ET <: Real
                @test mapreduce(v -> v + o, max, dy) == mapreduce(v -> v + o, max, y)
            end

            # the stored values of a row or column don't start from zero
            if ET <: Real && !(ET <: Unsigned)
                x  = sparse(-rand(ET(1):ET(10), m, n))
                dx = AT(x)
                @test nnz(dx) == m * n
                for dims in (:, 1, 2)
                    @test maximum(x; dims) == reduced(maximum(dx; dims))
                    @test minimum(-x; dims) == reduced(minimum(-dx; dims))
                end
                # the same with some implicit zeros
                x[1, :] .= 0
                dropzeros!(x)
                dx = AT(x)
                for dims in (:, 1, 2)
                    @test maximum(x; dims) == reduced(maximum(dx; dims))
                end
            end

            # empty dimensions
            for (k, l) in ((0, n), (m, 0), (0, 0))
                x  = spzeros(ET, k, l)
                dx = AT(x)
                @test sum(dx) == sum(x)
                @test collect(sum(dx; dims=1)) == sum(x; dims=1)
                @test collect(sum(dx; dims=2)) == sum(x; dims=2)
                @test collect(mapreduce(abs, +, dx; dims=1, init=zero(real(ET)))) == mapreduce(abs, +, x; dims=1, init=zero(real(ET)))
            end
        end
    end
end

function linalg(AT, eltypes)
    dense_AT = GPUArrays.dense_array_type(AT)
    @testset "Sparse matrix linear algebra" begin
        # sprandn only works on real or complex float types
        @testset "$ET" for ET in filter(isfloattype, eltypes)
            m = 10
            A  = sprandn_nozeros(ET, m, m, 0.2)
            B  = sprandn_nozeros(ET, m, m, 0.3)
            ZA = spzeros(ET, m, m)
            C  = I(div(m, 2))
            dA = AT(A)
            dB = AT(B)
            dZA = AT(ZA)
            @testset "opnorm and norm" begin
                @test opnorm(A, Inf) ≈ opnorm(dA, Inf)
                @test opnorm(A, 1)   ≈ opnorm(dA, 1)
                # SparseArrays.jl#859 implemented the 2-norm for SparseMatrixCSC
                if dA isa SparseMatrixCSC && isdefined(SparseArrays, :opnorm2est)
                    @test opnorm(Matrix(A), 2) ≈ opnorm(dA, 2)
                else
                    @test_throws ArgumentError opnorm(dA, 2)
                end
            end
            @testset "triu and tril op = $op" for op in (identity, transpose, adjoint)
                @test collect(triu(op(dA)))     ≈ triu(op(A))
                @test collect(triu(op(dA), 1))  ≈ triu(op(A), 1)
                @test collect(triu(op(dA), -1)) ≈ triu(op(A), -1)
                @test collect(tril(op(dA)))     ≈ tril(op(A))
                @test collect(tril(op(dA), 1))  ≈ tril(op(A), 1)
                @test collect(tril(op(dA), -1)) ≈ tril(op(A), -1)
                @test triu(op(dA), 1) isa AT
                @test tril(op(dA), 1) isa AT
            end
            @testset "kron opa = $opa, opb = $opb" for opa in (identity, transpose, adjoint), opb in (identity, transpose, adjoint)
                # there are no methods mixing a transposed and an adjoint operand
                if !(opa == transpose && opb == adjoint) && !(opa == adjoint && opb == transpose)
                    @test collect(kron(opa(dA), opb(dB)))  ≈ kron(opa(A), opb(B))
                    @test collect(kron(opa(dZA), opb(dB))) ≈ kron(opa(ZA), opb(B))
                end
            end
            @testset "kron with I opa = $opa" for opa in (identity, transpose, adjoint)
                @test collect(kron(opa(dA), C))  ≈ kron(opa(A), C)
                @test collect(kron(C, opa(dA)))  ≈ kron(C, opa(A))
                @test collect(kron(opa(dZA), C)) ≈ kron(opa(ZA), C)
                @test collect(kron(C, opa(dZA))) ≈ kron(C, opa(ZA))
            end
            @testset "reshape" begin
                @test collect(reshape(dA, (div(m, 2), 2m))) ≈ reshape(A, (div(m, 2), 2m))
            end
            @testset "droptol!" begin
                A2 = copy(A)
                dA2 = AT(A2)
                droptol!(A2, 0.5)
                @test droptol!(dA2, 0.5) === dA2
                @test collect(dA2) ≈ A2
                @test nnz(dA2) == nnz(A2)
            end
            @testset "findnz" begin
                # entries are ordered by column, but within a column in any order
                I_A, J_A, V_A = findnz(A)
                dI, dJ, dV = map(collect, findnz(dA))
                @test length(dI) == length(dJ) == length(dV) == nnz(A)
                @test issorted(dJ)
                @test sort(collect(zip(dJ, dI, dV))) == sort(collect(zip(J_A, I_A, V_A)))
            end
        end
    end
end

function transpose_matrix(AT, eltypes)
    @testset "Sparse matrix transpose and permutedims" begin
        @testset "$ET" for ET in eltypes
            m = 10
            n = 15
            x = sprand_nozeros(ET, m, n, 0.2)
            d_x = AT(x)

            @test collect(copy(transpose(d_x)))     == collect(transpose(x))
            @test collect(copy(adjoint(d_x)))       == collect(adjoint(x))
            @test collect(sparse(transpose(d_x)))   == collect(transpose(x))
            @test collect(sparse(adjoint(d_x)))     == collect(adjoint(x))
            @test collect(permutedims(d_x, (2, 1))) == collect(permutedims(x, (2, 1)))
            @test collect(permutedims(d_x, (1, 2))) == collect(x)
            @test collect(permutedims(d_x, [2, 1])) == collect(permutedims(x, [2, 1]))

            # the result has to stay on the device, in the format of the input
            @test copy(transpose(d_x))     isa AT
            @test copy(adjoint(d_x))       isa AT
            @test sparse(transpose(d_x))   isa AT
            @test sparse(adjoint(d_x))     isa AT
            @test permutedims(d_x, (2, 1)) isa AT

            @test_throws ArgumentError permutedims(d_x, (2, 2))
        end
    end
end

function iszero_vector(AT, eltypes)
    @testset "iszero SparseVector" begin
        @testset "$ET" for ET in eltypes
            m = 25

            # Test non-zero sparse vector
            x = sprand_nozeros(ET, m, 0.5)
            while iszero(x)
                x = sprand_nozeros(ET, m, 0.5)
            end
            d_x = AT(x)
            @test iszero(d_x) == iszero(x)
            @test iszero(d_x) == false

            # Test zero sparse vector (no stored elements)
            z = spzeros(ET, m)
            d_z = AT(z)
            @test iszero(d_z) == iszero(z)
            @test iszero(d_z) == true

            # Test sparse vector with stored zeros (e.g., after operations)
            # Create a sparse vector then multiply by zero
            x_zeros = x .* zero(ET)
            d_x_zeros = d_x .* zero(ET)
            @test iszero(d_x_zeros) == iszero(x_zeros)
            @test iszero(d_x_zeros) == true
        end
    end
end

function iszero_matrix(AT, eltypes)
    @testset "iszero SparseMatrix" begin
        @testset "$ET" for ET in eltypes
            m, n = 10, 10

            # Test non-zero sparse matrix
            A = sprand_nozeros(ET, m, n, 0.5)
            while iszero(A)
                A = sprand_nozeros(ET, m, n, 0.5)
            end
            dA = AT(A)
            @test iszero(dA) == iszero(A)
            @test iszero(dA) == false

            # Test zero sparse matrix (no stored elements)
            ZA = spzeros(ET, m, n)
            dZA = AT(ZA)
            @test iszero(dZA) == iszero(ZA)
            @test iszero(dZA) == true

            # Test sparse matrix with stored zeros
            A_zeros = A .* zero(ET)
            dA_zeros = dA .* zero(ET)
            @test iszero(dA_zeros) == iszero(A_zeros)
            @test iszero(dA_zeros) == true
        end
    end
end
