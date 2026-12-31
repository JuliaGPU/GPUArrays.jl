@testsuite "linalg/core" (AT, eltypes) -> begin
    @testset "adjoint and transpose" begin
        @test compare(adjoint, AT, rand(Float32, 32, 32))
        @test compare(adjoint!, AT, rand(Float32, 32, 32), rand(Float32, 32, 32))
        @test compare(adjoint!, AT, rand(Float32, 1, 32), rand(Float32, 32))
        @test compare(adjoint!, AT, rand(Float32, 32), rand(Float32, 1, 32))
        @test compare(adjoint!, AT, rand(Float32, 32, 0), rand(Float32, 0, 32))
        @test compare(adjoint!, AT, rand(Float32, 0, 32), rand(Float32, 32, 0))
        @test compare(transpose, AT, rand(Float32, 32, 32))
        @test compare(transpose!, AT, rand(Float32, 32, 32), rand(Float32, 32, 32))
        @test compare(transpose!, AT, rand(Float32, 1, 32), rand(Float32, 32))
        @test compare(transpose!, AT, rand(Float32, 32), rand(Float32, 1, 32))
        @test compare(transpose!, AT, rand(Float32, 32, 0), rand(Float32, 0, 32))
        @test compare(transpose!, AT, rand(Float32, 0, 32), rand(Float32, 32, 0))
        @test compare((x,y)->copyto!(x, adjoint(y)), AT, rand(Float32, 32, 32), rand(Float32, 32, 32))
        @test compare((x,y)->copyto!(x, transpose(y)), AT, rand(Float32, 32, 32), rand(Float32, 32, 32))
        @test compare(transpose!, AT, Array{Float32}(undef, 32, 32), rand(Float32, 32, 32))
        @test compare(transpose!, AT, Array{Float32}(undef, 128, 32), rand(Float32, 32, 128))
        # partial tiles along both dimensions
        @test compare(transpose!, AT, rand(Float32, 70, 45), rand(Float32, 45, 70))
        if ComplexF32 in eltypes
            @test compare(adjoint!, AT, rand(ComplexF32, 70, 45), rand(ComplexF32, 45, 70))
        end

        # like Base, `copyto!` copies all of the wrapped source in linear order into the
        # leading elements of a destination of any shape
        @testset "copyto! from $f of a differently-shaped source" for f in (adjoint, transpose)
            copy_wrapped!(x, y) = copyto!(x, f(y))
            @test compare(copy_wrapped!, AT, rand(Float32, 0), rand(Float32, 0))
            @test compare(copy_wrapped!, AT, rand(Float32, 40), rand(Float32, 32))
            @test compare(copy_wrapped!, AT, rand(Float32, 2, 3), rand(Float32, 2, 2))
            @test compare(copy_wrapped!, AT, rand(Float32, 70, 50), rand(Float32, 45, 70))
            if ComplexF32 in eltypes
                @test compare(copy_wrapped!, AT, rand(ComplexF32, 32), rand(ComplexF32, 32))
                @test compare(copy_wrapped!, AT, rand(ComplexF32, 3, 3), rand(ComplexF32, 2, 3))
            end
            @test_throws BoundsError copyto!(AT(rand(Float32, 2, 1)), f(AT(rand(Float32, 2, 2))))
            @test compare(x -> copyto!(x, f(x)), AT, rand(Float32, 2, 3))
        end

        @testset "copyto! from $f of the destination" for f in (adjoint, transpose)
            @test compare(x -> copyto!(x, f(x)), AT, rand(Float32, 64, 64))
        end
    end

    @testset "tr" begin
        @test compare(tr, AT, rand(Float32, 32, 32))
    end

    @testset "permutedims" begin
        @test compare(x -> permutedims(x, (2, 1)), AT, rand(Float32, 2, 3))
        @test compare(x -> permutedims(x, (2, 1, 3)), AT, rand(Float32, 4, 5, 6))
        @test compare(x -> permutedims(x, (3, 1, 2)), AT, rand(Float32, 4, 5, 6))
        @test compare(x -> permutedims(x, (2, 1)), AT, rand(Float32, 0, 3))
        @test compare(x -> permutedims(x, (3, 1, 2)), AT, rand(Float32, 4, 0, 6))
        if ComplexF32 in eltypes
            @test compare(x -> permutedims(x, [2,1,4,3]), AT, randn(ComplexF32,3,4,5,1))
            # test UInt64 version to make sure it works properly when array length is larger than typemax of UInt32.
            AT <: GPUArrays.AbstractGPUArray && @test let
                x = randn(ComplexF32,3,4,5,1)
                y = permutedims(x, (2,1,4,3))
                Array(GPUArrays._permutedims!(UInt64, AT(zero(y)), AT(x), (2,1,4,3))) ≈ y
            end
        end
        # high dimensional tensor
        @test compare(x -> permutedims(x, 18:-1:1), AT, rand(Float32, 4, [2 for _ = 2:18]...))
        # test the Uint64 type version for large array permutedims
        AT <: GPUArrays.AbstractGPUArray && @test let
            x = rand(Float32, 4, [2 for _ = 2:18]...)
            pm = (18:-1:1...,)
            y = permutedims(x, pm)
            Array(GPUArrays._permutedims!(UInt64, AT(zero(y)), AT(x), pm)) ≈ y
        end
        # the identity permutation
        @test compare(x -> permutedims(x, [1, 2]), AT, rand(Float32, 4, 4))
        # a wrapped source: a view through an array of indices
        inds = rand(1:100, 150, 150)
        @test compare(x -> permutedims(view(x, inds, :), (3, 2, 1)), AT, rand(Float32, 100, 100))
    end


    @testset "symmetric" begin
        @testset "Hermitian" begin
            A    = rand(Float32,2,2)
            A    = A*A'+I #posdef
            d_A  = AT(A)
            # (LinearAlgebra's method used to zero the diagonal with scalar indexing)
            @test similar(Hermitian(d_A, :L), Float32) isa Hermitian{Float32, <:AT}
        end

        @testset "copyto! from $W{$S}, uplo=$uplo, into $T" for W in (Symmetric, Hermitian), uplo in (:U, :L),
                                                                (S, T) in ((Float32, Float32), (Float32, Float64), (Float32, ComplexF32),
                                                                           (ComplexF32, ComplexF32), (ComplexF32, ComplexF64))
            (S in eltypes && T in eltypes) || continue
            @test compare((x, y) -> copyto!(x, W(y, uplo)), AT, zeros(T, 4, 4), rand(S, 4, 4))
            @test compare((x, y) -> copyto!(x, W(view(y, 2:4, 2:4), uplo)), AT, zeros(T, 3, 3), rand(S, 4, 4))
            @test compare((x, y) -> copyto!(view(x, 2:5, 1:2:7), W(y, uplo)), AT, zeros(T, 6, 7), rand(S, 4, 4))
            # like Base, into a destination of another shape, in linear order
            @test compare((x, y) -> copyto!(x, W(y, uplo)), AT, zeros(T, 2, 9), rand(S, 4, 4))
            @test_throws BoundsError copyto!(AT(zeros(T, 3, 3)), W(AT(rand(S, 4, 4)), uplo))
            # (Julia 1.10 and 1.11 don't unalias these copies on the CPU, so compare with a copy)
            if AT <: AbstractGPUArray && S == T
                @testset "aliased" for f in (identity, x -> view(x, 4:-1:1, :))
                    x = rand(S, 4, 4)
                    y = AT(x)
                    @test Array(copyto!(y, W(f(y), uplo))) == Matrix(W(f(x), uplo))
                end
            end
        end

        @testset "copyto! from $W, uplo=$uplo, entries it hides" for W in (Symmetric, Hermitian), uplo in (:U, :L)
            Int32 in eltypes || continue
            # the stored entries outside the wrapper's triangle don't convert to Int32
            y = [(uplo == :U ? i <= j : i >= j) ? Float32(i + j) : 0.5f0 for i in 1:4, j in 1:4]
            @test compare((x, y) -> copyto!(x, W(y, uplo)), AT, zeros(Int32, 4, 4), y)
        end

        @testset "issymmetric/ishermitian" begin
            n = 128
            areal = randn(n,n)/2
            aimg  = randn(n,n)/2

            @testset for eltya in (Float32, Float64, ComplexF32, ComplexF64)
                if !(eltya in eltypes)
                    continue
                end
                a = convert(Matrix{eltya}, eltya <: Complex ? complex.(areal, aimg) : areal)
                asym = transpose(a) + a        # symmetric indefinite
                aherm = a' + a                 # Hermitian indefinite
                @test issymmetric(AT(asym))
                @test ishermitian(AT(aherm))
                @test !issymmetric(AT(a))
                @test !ishermitian(AT(a))

                # non-square matrices are neither, even when all entries are equal
                z = AT(zeros(eltya, 2, 3))
                @test !issymmetric(z)
                @test !ishermitian(z)
            end
        end
    end
end

@testsuite "linalg/triangular" (AT, eltypes)->begin
    @testset "triangular" begin
        @testset "copytri!" begin
            @testset for eltya in (Float32, Float64, ComplexF32, ComplexF64), uplo in ('U', 'L'), conjugate in (true, false), diag in (true, false)
                if !(eltya in eltypes)
                    continue
                end
                n = 128
                areal = randn(n,n)/2
                aimg  = randn(n,n)/2
                a = convert(Matrix{eltya}, eltya <: Complex ? complex.(areal, aimg) : areal)
                @test compare(x -> LinearAlgebra.copytri!(x, uplo, conjugate, diag), AT, a)
            end
        end

        if isdefined(LinearAlgebra, :copytrito!)
            @testset "copytrito!" begin
                @testset for T in representative_eltypes(eltypes), uplo in ('L', 'U')
                    n = 16
                    A = rand(T,n,n)
                    B = zeros(T,n,n)
                    @test compare(copytrito!, AT, B, A, uplo)
                end
                @testset for T in representative_eltypes(eltypes), uplo in ('L', 'U')
                    n = 16
                    m = 32
                    A = uplo == 'U' ? rand(T,m,n) : rand(T,n,m)
                    B = zeros(T,n,n)
                    @test compare(copytrito!, AT, B, A, uplo)
                end
            end
        end

        @testset "copyto! for triangular" begin
            for TR in (UpperTriangular, LowerTriangular)
                cpu_a = Array{Float32}(undef, 128, 128)
                gpu_a = AT{Float32}(undef, 128, 128)
                gpu_b = AT{Float32}(undef, 128, 128)

                copyto!(gpu_a, rand(Float32, (128,128)))
                copyto!(cpu_a, TR(gpu_a))
                @test cpu_a == Array(collect(TR(gpu_a)))

                copyto!(gpu_a, rand(Float32, (128,128)))
                gpu_c = copyto!(gpu_b, TR(gpu_a))
                @test all(Array(gpu_b) .== TR(Array(gpu_a)))
                @test gpu_c isa AT
            end

            for TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
                gpu_a = AT(rand(Float32, (128,128))) |> TR
                gpu_b = AT{Float32}(undef, 128, 128) |> TR

                gpu_c = copyto!(gpu_b, gpu_a)
                @test all(TR(Array(parent(gpu_b))) .== TR(Array(parent(gpu_a))))
                @test all(TR(Array(parent(gpu_c))) .== TR(Array(parent(gpu_a))))
                @test gpu_c isa TR
            end

            # like Base, into a destination of another shape, in linear order
            @testset "differently-shaped destination, $TR" for TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
                @test compare((x, y) -> copyto!(x, TR(y)), AT, rand(Float32, 1, 9), rand(Float32, 3, 3))
                @test compare((x, y) -> copyto!(x, TR(y)), AT, rand(Float32, 4, 3), rand(Float32, 3, 3))
                @test compare((x, y) -> copyto!(x, TR(y)), AT, rand(Float32, 1, 3), rand(Float32, 0, 0))
                @test_throws BoundsError copyto!(AT(rand(Float32, 2, 2)), TR(AT(rand(Float32, 3, 3))))
            end

            @testset "$TR{$S} into $T, $f" for TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular),
                                               (S, T) in ((Float32, Float32), (Float32, Float64), (Float32, ComplexF32), (ComplexF32, ComplexF64)),
                                               f in (identity, transpose, adjoint)
                (S in eltypes && T in eltypes) || continue
                @test compare((x, y) -> copyto!(x, TR(f(y))), AT, zeros(T, 4, 4), rand(S, 4, 4))
                @test compare((x, y) -> copyto!(x, TR(f(y))), AT, zeros(T, 2, 9), rand(S, 4, 4))
                @test compare((x, y) -> copyto!(view(x, 2:5, 1:2:7), TR(f(y))), AT, zeros(T, 6, 7), rand(S, 4, 4))
            end

            @testset "$TR, entries it hides" for TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
                Int32 in eltypes || continue
                # the stored entries outside the wrapper's structure don't convert to Int32
                upper = TR <: Union{UpperTriangular, UnitUpperTriangular}
                unit = TR <: Union{UnitUpperTriangular, UnitLowerTriangular}
                y = [(upper ? i < j : i > j) || (!unit && i == j) ? Float32(i + j) : 0.5f0 for i in 1:4, j in 1:4]
                @test compare((x, y) -> copyto!(x, TR(y)), AT, zeros(Int32, 4, 4), y)
            end

            # (Julia 1.10 and 1.11 don't unalias these copies on the CPU, so compare with a copy)
            AT <: AbstractGPUArray && @testset "$TR, aliased" for TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular),
                                        f in (identity, x -> view(x, 4:-1:1, :), transpose)
                x = rand(Float32, 4, 4)
                y = AT(x)
                @test Array(copyto!(y, TR(f(y)))) == Matrix(TR(f(x)))
            end
        end

        @testset "istril" begin
            for rows in 3:4, cols in 3:4, diag in -4:4
                A = tril(rand(Float32, rows,cols), diag)
                B = AT(A)
                @test istril(A) == istril(B)
            end
        end

        @testset "istriu" begin
            for rows in 3:4, cols in 3:4, diag in -4:4
                A = triu(rand(Float32, rows,cols), diag)
                B = AT(A)
                @test istriu(A) == istriu(B)
            end
        end

        @testset "istril/istriu of triangular wrappers" begin
            n = 4
            parents = (triu(rand(Float32, n, n)), tril(rand(Float32, n, n)),
                       Float32.(diagm(0 => rand(n))), Float32.(diagm(1 => rand(n-1))),
                       Float32.(diagm(-1 => rand(n-1))), zeros(Float32, n, n))
            for A in parents, k in -2:2, f in (identity, transpose, adjoint)
                B = AT(A)
                # querying the opposite triangularity used to scan the wrapper with
                # scalar indexing; these hit e.g. 2-arg ldiv!/rdiv! solver selection
                @test istriu(LowerTriangular(f(B)), k) == istriu(LowerTriangular(f(A)), k)
                @test istriu(UnitLowerTriangular(f(B)), k) == istriu(UnitLowerTriangular(f(A)), k)
                @test istril(UpperTriangular(f(B)), k) == istril(UpperTriangular(f(A)), k)
                @test istril(UnitUpperTriangular(f(B)), k) == istril(UnitUpperTriangular(f(A)), k)
            end
        end

        @testset "mul! + Triangular" begin
            @testset "trimatmul! ($TR x $T, $f)" for T in (Float32, ComplexF32), TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), f in (identity, transpose, adjoint)
                if !(T in eltypes)
                    continue
                end
                n = 128
                A = AT(rand(T, n,n))
                b = AT(rand(T, n))
                Ct = AT(fill(T(NaN), n))
                C = fill(T(NaN), n)
                mul!(Ct, f(TR(A)), b)
                mul!(C, f(TR(collect(A))), collect(b))
                @test collect(Ct) ≈ C

                B = AT(rand(T, n, n))
                Ct = AT(fill(T(NaN), n, n))
                C = fill(T(NaN), n, n)
                mul!(Ct, f(TR(A)), B)
                mul!(C, f(TR(collect(A))), collect(B))
                @test collect(Ct) ≈ C

                # 2-arg form overwrites the right hand side (also used by *)
                @test collect(lmul!(f(TR(A)), copy(b))) ≈ lmul!(f(TR(collect(A))), collect(b))
                @test collect(lmul!(f(TR(A)), copy(B))) ≈ lmul!(f(TR(collect(A))), collect(B))
                @test collect(f(TR(A)) * B) ≈ f(TR(collect(A))) * collect(B)
            end

            @testset "mattrimul ($TR x $T, $f)" for T in (Float32, ComplexF32), TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), f in (identity, transpose, adjoint)
                if !(T in eltypes)
                    continue
                end
                n = 128
                A = AT(rand(T, n,n))
                B = AT(rand(T, n, n))
                Ct = AT(fill(T(NaN), n, n))
                C = fill(T(NaN), n, n)
                mul!(Ct, A, f(TR(B)))
                mul!(C, collect(A), f(TR(collect(B))))
                @test collect(Ct) ≈ C

                # 2-arg form overwrites the left hand side (also used by *)
                @test collect(rmul!(copy(A), f(TR(B)))) ≈ rmul!(collect(A), f(TR(collect(B))))
                @test collect(A * f(TR(B))) ≈ collect(A) * f(TR(collect(B)))
            end
            @testset "matmul! with nonzero β ($TR1 x $TR2)" for T in (Float32, ComplexF32), TR1 in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), TR2 in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
                if !(T in eltypes)
                    continue
                end
                n = 128
                A = AT(rand(T, n, n))
                B = AT(rand(T, n, n))
                Ct = AT(rand(T, n, n))
                C = collect(Ct)
                mul!(Ct, TR1(A), TR2(B), 1, -1)
                mul!(C, TR1(collect(A)), TR2(collect(B)), 1, -1)
                @test collect(Ct) ≈ C
                # general case: α≠1 and β≠0 together
                Et = AT(rand(T, n, n))
                E = collect(Et)
                mul!(Et, TR1(A), TR2(B), 3, 2)
                mul!(E, TR1(collect(A)), TR2(collect(B)), 3, 2)
                @test collect(Et) ≈ E
            end
            # (β=0 only changes how the kernels store the result, so each wrapper on either side,
            # in products of the same and of opposite triangles, covers it; every pair compiles
            # its own kernels)
            @testset "matmul! is write-only for β=0 ($TR1 x $TR2)" for T in (Float32, ComplexF32), (TR1, TR2) in zip((UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), (UnitUpperTriangular, UnitLowerTriangular, LowerTriangular, UpperTriangular))
                if !(T in eltypes)
                    continue
                end
                n = 128
                A = AT(rand(T, n, n))
                B = AT(rand(T, n, n))
                # C starts as NaN: with β=0 it must be ignored (not multiplied), α≠1 to reach this path
                Ct = AT(fill(T(NaN), n, n))
                C = collect(Ct)
                mul!(Ct, TR1(A), TR2(B), 2, 0)
                mul!(C, TR1(collect(A)), TR2(collect(B)), 2, 0)
                @test collect(Ct) ≈ C
            end
            @testset "partial tiles, unread entries ($TR, $f)" for T in (Float32, ComplexF32), TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), f in (identity, transpose, adjoint)
                if !(T in eltypes)
                    continue
                end
                # sizes that aren't a multiple of the kernel's tile size
                n, m = 40, 23
                # NaN wherever the wrapper must not read: the other triangle, and a unit diagonal
                upper = TR <: Union{UpperTriangular, UnitUpperTriangular}
                unit = TR <: Union{UnitUpperTriangular, UnitLowerTriangular}
                A = [(upper ? i <= j : i >= j) && !(unit && i == j) ? rand(T) : T(NaN) for i in 1:n, j in 1:n]
                B = rand(T, n, m)
                D = rand(T, m, n)
                C = rand(T, n, n)
                Ad = AT(A)
                @test collect(f(TR(Ad)) * AT(B)) ≈ f(TR(A)) * B
                @test collect(AT(D) * f(TR(Ad))) ≈ D * f(TR(A))
                @test collect(mul!(AT(C), f(TR(Ad)), f(TR(Ad)), 2, 3)) ≈ mul!(copy(C), f(TR(A)), f(TR(A)), 2, 3)
            end
        end

        @testset "ldiv!/rdiv! + Triangular" begin
            # n = 150 spans several diagonal blocks of the blocked solver, with a partial last one
            @testset "trimatdiv ($TR \\ $T, $f, n=$n)" for T in (Float32, ComplexF32), TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), f in (identity, transpose, adjoint), n in (32, 150)
                if !(T in eltypes)
                    continue
                end
                # strictly diagonally dominant, so the solve is well-conditioned
                # (also keeps the unit-diagonal wrappers well-conditioned)
                A = rand(T, n, n) / n + I
                b = rand(T, n)
                B = rand(T, n, 5)
                Ad, bd, Bd = AT(A), AT(b), AT(B)

                @test collect(f(TR(Ad)) \ bd) ≈ f(TR(A)) \ b
                @test collect(f(TR(Ad)) \ Bd) ≈ f(TR(A)) \ B

                Cd = ldiv!(AT(fill(T(NaN), n)), f(TR(Ad)), bd)
                C = ldiv!(fill(T(NaN), n), f(TR(A)), b)
                @test collect(Cd) ≈ C

                # 2-arg form overwrites the right hand side
                Cd = ldiv!(f(TR(Ad)), copy(Bd))
                C = ldiv!(f(TR(A)), copy(B))
                @test collect(Cd) ≈ C

                # mixed element types, which vendor libraries leave to the generic solver
                if T <: Complex && real(T) in eltypes
                    Ar = real(A)
                    @test collect(f(TR(AT(Ar))) \ Bd) ≈ f(TR(Ar)) \ B
                end

                # a narrower destination only rounds the solution, not the right-hand side
                # (LinearAlgebra's upper-triangular solve doesn't, so skip the CPU reference)
                if AT <: GPUArrays.AbstractGPUArray && T == Float32 && Int in eltypes &&
                   TR in (UpperTriangular, LowerTriangular)
                    bh = T.(1:n) ./ 2
                    @test collect(ldiv!(AT(zeros(Int, n)), f(TR(AT(Matrix{T}(I/2, n, n)))), AT(bh))) == 1:n
                end
            end

            @testset "mattridiv ($T / $TR, $f, n=$n)" for T in (Float32, ComplexF32), TR in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), f in (identity, transpose, adjoint), n in (32, 150)
                if !(T in eltypes)
                    continue
                end
                A = rand(T, n, n) / n + I
                B = rand(T, 5, n)
                Ad, Bd = AT(A), AT(B)

                @test collect(Bd / f(TR(Ad))) ≈ B / f(TR(A))

                Cd = rdiv!(copy(Bd), f(TR(Ad)))
                C = rdiv!(copy(B), f(TR(A)))
                @test collect(Cd) ≈ C
            end
        end

        @testset "mul! + Symmetric/Hermitian" begin
            # with BLAS eltypes these dispatch through generic_matmatmul_wrapper!'s
            # SymmHemmGeneric path, which must not end up in BLAS.symm!/hemm!
            @testset "$W{$T}, uplo=$uplo" for T in (Float32, ComplexF32), W in (Symmetric, Hermitian), uplo in (:U, :L)
                if !(T in eltypes)
                    continue
                end
                n = 33  # not a multiple of the matmul tile size
                A = AT(rand(T, n, n))
                B = AT(rand(T, n, n))
                b = AT(rand(T, n))

                # matrix-matrix, wrapped on either side
                Ct = AT(zeros(T, n, n))
                C = zeros(T, n, n)
                mul!(Ct, W(A, uplo), B)
                mul!(C, W(collect(A), uplo), collect(B))
                @test collect(Ct) ≈ C

                mul!(Ct, B, W(A, uplo))
                mul!(C, collect(B), W(collect(A), uplo))
                @test collect(Ct) ≈ C

                # general case: α≠1 and β≠0 together
                Et = AT(rand(T, n, n))
                E = collect(Et)
                mul!(Et, W(A, uplo), B, 3, 2)
                mul!(E, W(collect(A), uplo), collect(B), 3, 2)
                @test collect(Et) ≈ E

                # with a transposed operand, which BLAS can't take
                for op in (transpose, adjoint)
                    mul!(Ct, W(A, uplo), op(B))
                    mul!(C, W(collect(A), uplo), op(collect(B)))
                    @test collect(Ct) ≈ C
                    mul!(Ct, op(B), W(A, uplo))
                    mul!(C, op(collect(B)), W(collect(A), uplo))
                    @test collect(Ct) ≈ C
                end

                # matrix-vector
                ct = AT(zeros(T, n))
                c = zeros(T, n)
                mul!(ct, W(A, uplo), b)
                mul!(c, W(collect(A), uplo), collect(b))
                @test collect(ct) ≈ c

                # a wide output, large enough for the blocked matmul kernel
                n, m = 65, 8066
                A = AT(rand(T, n, n))
                B = AT(rand(T, n, m))
                Ct = AT(zeros(T, n, m))
                mul!(Ct, W(A, uplo), B)
                @test collect(Ct) ≈ W(collect(A), uplo) * collect(B)
                B = AT(rand(T, m, n))
                Ct = AT(zeros(T, m, n))
                mul!(Ct, B, W(A, uplo))
                @test collect(Ct) ≈ collect(B) * W(collect(A), uplo)
            end
        end
    end
end

@testsuite "linalg/core/vectors and scaling" (AT, eltypes)->begin
    @testset "diagm" begin
        @testset "$elty" for elty in (Float32, ComplexF32)
            m = 128
            A = AT(rand(elty, m))
            B = AT(rand(elty, m - 1))
            diagA = diagm(A)
            diagB = diagm(1 => B)
            @test eltype(diagA) == elty
            @test eltype(diagB) == elty
            @test size(diagA) == (m, m)
            @test size(diagB) == (m, m)
            diagind_A = diagind(diagA, 0)
            diagind_B = diagind(diagB, 1)
            @test collect(diagA[diagind_A]) == collect(A)
            @test collect(diagB[diagind_B]) == collect(B)
        end
    end

    @testset "mul! + UniformScaling" begin
        @testset "$elty" for elty in (Float32, ComplexF32)
            if !(elty in eltypes)
                continue
            end
            n = 128
            s = rand(elty)
            I_s = UniformScaling(s)

            # Test vector operations
            a = AT(rand(elty, n))
            b = AT(rand(elty, n))
            b_copy = copy(b)

            # Test mul!(a, I*s, b) - should compute a = s * b
            mul!(a, I_s, b)
            @test collect(a) ≈ s .* collect(b_copy)

            # Test mul!(a, b, s) - should compute a = b * s
            a = AT(rand(elty, n))
            mul!(a, b, s)
            @test collect(a) ≈ collect(b_copy) .* s

            # Test matrix operations
            A = AT(rand(elty, n, n))
            B = AT(rand(elty, n, n))
            B_copy = copy(B)

            # Test mul!(A, I*s, B)
            mul!(A, I_s, B)
            @test collect(A) ≈ s .* collect(B_copy)

            # Test mul!(A, B, s)
            A = AT(rand(elty, n, n))
            mul!(A, B, s)
            @test collect(A) ≈ collect(B_copy) .* s

            # views and SubArray
            vB = @view B[1:n, 1:n]
            mul!(vB, 42, I)
            mul!(B_copy, 42, I)
            @test collect(B) ≈ collect(B_copy)

            # five arg mul!
            @test compare(mul!, AT, rand(elty, 32, 32), rand(elty), LinearAlgebra.UniformScaling(rand(elty)), rand(elty), rand(elty))
            @test compare(mul!, AT, rand(elty, 32, 32), rand(elty), LinearAlgebra.UniformScaling(rand(elty)), rand(elty), zero(elty))
            @test compare(mul!, AT, rand(elty, 32, 32), rand(elty), LinearAlgebra.UniformScaling(zero(elty)), rand(elty), rand(elty))
        end
    end

    @testset "mul! + SubArray" begin
        @testset "$elty" for elty in (Float32, ComplexF32)
            n = 16
            hA = rand(elty, n, 2)
            A = AT(hA)
            hB = zeros(elty, 2n, 2)
            B = AT(hB)
            vB = @view B[1:n, 1:2]
            vhB = @view hB[1:n, 1:2]
            mul!(vB, I, A)
            mul!(vhB, I, hA)
            @test collect(B) ≈ hB
            mul!(vB, 5, A)
            mul!(vhB, 5, hA)
            @test collect(B) ≈ hB
        end
    end

    # back-ends pass floating-point types of every width to BLAS libraries; the integer ones
    # take GPUArrays' broadcasts and reductions
    blas_eltypes = representative_eltypes(eltypes; keep=filter(isfloattype, eltypes))
    @testset "lmul! and rmul!" begin
        @testset "$T ($a,$b)" for (a,b) in [((3,4),(4,3)), ((3,), (1,3)), ((1,3), (3))], T in blas_eltypes
            @test compare(rmul!, AT, rand(T, a), Ref(rand(T)))
            @test compare(lmul!, AT, Ref(rand(T)), rand(T, b))
        end
    end

    @testset "axp{b}y" begin
        @testset "$T" for T in blas_eltypes
            @test compare(axpby!, AT, Ref(rand(T)), rand(T,5), Ref(rand(T)), rand(T,5))
            @test compare(axpy!, AT, Ref(rand(T)), rand(T,5), rand(T,5))
        end
    end

    @testset "dot" begin
        @testset "$T" for T in blas_eltypes
            @test compare(dot, AT, rand(T,5), rand(T, 5))
        end
    end

    @testset "rotate!" begin
        @testset "$T" for T in blas_eltypes
            @test compare(rotate!, AT, rand(T,5), rand(T,5), Ref(rand(real(T))), Ref(rand(T)))
        end
    end

    @testset "reflect!" begin
        @testset "$T" for T in blas_eltypes
            @test compare(reflect!, AT, rand(T,5), rand(T,5), Ref(rand(real(T))), Ref(rand(T)))
        end
    end

    @testset "iszero and isone" begin
        @testset "$T" for T in representative_eltypes(eltypes)
            A = one(AT(rand(T, 2, 2)))
            @test isone(A)
            @test iszero(A) == false

            A = zero(AT(rand(T, 2, 2)))
            @test iszero(A)
            @test isone(A) == false
        end
    end

    @testset "det, logdet and logabsdet" begin
        @testset "$T" for T in filter(in(eltypes), (Float32, ComplexF32))
            S = rand(T, 8, 8)
            S = S * S' + 8I
            # even and odd row swaps, a negative pivot, and a singular matrix
            for A in (S, T[0 1; 1 0] + T(0.1)I, T[-2 1; 1 3], T[1 2; 2 4])
                F = lu(A; check=false)
                dF = LU(AT(F.factors), AT(F.ipiv), F.info)
                @test det(dF) ≈ det(F)
                @test all(logabsdet(dF) .≈ logabsdet(F))
            end
            F = lu(S)
            @test logdet(LU(AT(F.factors), AT(F.ipiv), F.info)) ≈ logdet(F)
            # factors in a strided view, as `lu!` of a view returns them
            dV = view(AT([F.factors; zeros(T, 1, 8)]), 1:8, :)
            @test det(LU(dV, AT(F.ipiv), F.info)) ≈ det(F)

            C = cholesky(S)
            dC = Cholesky(AT(C.factors), C.uplo, C.info)
            @test det(dC) ≈ det(C)
            @test logdet(dC) ≈ logdet(C)
            @test all(logabsdet(dC) .≈ logabsdet(C))
            dV = view(AT([C.factors; zeros(T, 1, 8)]), 1:8, :)
            @test det(Cholesky(dV, C.uplo, C.info)) ≈ det(C)

            # an odd number of negative diagonal entries
            A = rand(T, 7, 7) - 2I
            @testset "$f $g" for f in (UpperTriangular, LowerTriangular),
                              g in (identity, adjoint, transpose)
                @test all(logabsdet(f(g(AT(A)))) .≈ logabsdet(f(g(A))))
            end
        end

        # products keep the element type, as in LinearAlgebra, instead of widening it
        if Int32 in eltypes
            A = Int32[2 1; 0 -3]
            F = LU(A, Int32[1, 2], 0)
            dF = LU(AT(A), AT(Int32[1, 2]), 0)
            @test det(dF) === det(F)
            # the logarithms of integers are `Float64`s
            if Float64 in eltypes
                @test logabsdet(dF)[2] === logabsdet(F)[2]
                @test logabsdet(UpperTriangular(AT(A)))[2] === logabsdet(UpperTriangular(A))[2]
            end
        end
    end
end

@testsuite "linalg/kron" (AT, eltypes) -> begin
    @testset "$T, $opa, $opb" for T in representative_eltypes(eltypes), opa in (vec, identity, transpose, adjoint), opb in (vec, identity, transpose, adjoint)
        @test compare(kron, AT, opa(rand(T, 16, 32)), opb(rand(T, 64, 8)))
    end

    # Diagonal
    @testset "$T" for T in filter(T -> T == Float32 || T == Float64, eltypes)
        n, m = 16, 8
        a, b = rand(T, n), rand(T, m)

        # Diagonal*Diagonal
        R = kron(Diagonal(adapt(AT, a)), Diagonal(adapt(AT, b)))
        @test R isa Diagonal
        @test Array(R.diag) ≈ kron(a, b)

        # Diagonal*Dense and Dense*Diagonal, also with an isbits diagonal (kept on the host by adapt)
        for D in (Diagonal(a), Diagonal(1:n)), x in (rand(T, m), rand(T, m, m)), op in (identity, transpose, adjoint)
            dD, dx = adapt(AT, D), op(adapt(AT, x))
            @test Array(@inferred kron(dD, dx)) ≈ kron(D, op(x))
            @test Array(@inferred kron(dx, dD)) ≈ kron(op(x), D)
        end

        B = rand(T, m, m)
        A = rand(T, n, n)

        # kron! Diagonal*Diagonal
        C1 = Diagonal(adapt(AT, zeros(T, n * m)))
        kron!(C1, Diagonal(adapt(AT, a)), Diagonal(adapt(AT, b)))
        @test C1 isa Diagonal
        @test Array(C1.diag) ≈ kron(a, b)

        # kron! Diagonal*Dense
        C2 = adapt(AT, zeros(T, n * m, n * m))
        kron!(C2, Diagonal(adapt(AT, a)), adapt(AT, B))
        @test Array(C2) ≈ kron(Matrix(Diagonal(a)), B)

        # kron! Dense*Diagonal
        C3 = adapt(AT, zeros(T, n * m, n * m))
        kron!(C3, adapt(AT, A), Diagonal(adapt(AT, b)))
        @test Array(C3) ≈ kron(A, Matrix(Diagonal(b)))
    end
end

@testsuite "linalg/diagonal" (AT, eltypes) -> begin
    @testset "Array + Diagonal" begin
        n = 128
        A = AT(rand(Float32, (n,n)))
        d = AT(rand(Float32, n))
        D = Diagonal(d)
        B = A + D
        @test collect(B) ≈ collect(A) + collect(D)
    end

    @testset "copy diagonal" begin
        a = AT(rand(Float32, 10))
        D = Diagonal(a)
        C = copy(D)
        @test C isa Diagonal
        @test C.diag isa AT
        @test collect(D) == collect(C)
    end

    @testset "copyto! diagonal" begin
        D = Diagonal(AT(rand(Float32, 10)))
        C = Diagonal(AT(zeros(Float32, 10)))
        @test copyto!(C, D) === C
        @test C.diag isa AT
        @test collect(C) == collect(D)

        D = Diagonal(AT(Int32.(1:10)))
        copyto!(C, D)
        @test collect(C) == Diagonal(Float32.(1:10))
    end

    @testset "cholesky + Diagonal" begin
        n = 128
        # Add one in order prevent failures due to random numbers being zero
        d = AT(zeros(Float32, n) .+ one(Float32))
        D = Diagonal(d)
        F = collect(D)
        @test collect(cholesky(D).U) ≈ collect(cholesky(F).U)
        @test collect(cholesky(D).L) ≈ collect(cholesky(F).L)

        d = AT([1f0, 2f0, -1f0, 0f0])
        D = Diagonal(d)
        @test cholesky(D, check = false).info == 3
    end

    @testset "\\ + Diagonal" begin
        n = 128
        d = AT(rand(Float32, n))
        D = Diagonal(d)
        b = AT(rand(Float32, n))
        B = AT(rand(Float32, n, n))
        @test collect(D \ b) ≈ Diagonal(collect(d)) \ collect(b)
        @test collect(D \ B) ≈ Diagonal(collect(d)) \ collect(B)

        d = ones(Float32, n)
        d[rand(1:n)] = 0
        d = AT(d)
        D = Diagonal(d)
        @test_throws SingularException D \ B
    end

    #TODO: Refactor
    @testset "mul! + Diagonal" begin
        @testset "$elty" for elty in (Float32, ComplexF32)
            if !(elty in eltypes)
                continue
            end
            n = 128
            d = AT(rand(elty, n))
            d2 = AT(rand(elty, n))
            D = Diagonal(d)
            D2 = Diagonal(d2)
            B = AT(rand(elty, n, n))
            X = AT(zeros(elty, n, n))
            Y = zeros(elty, n, n)
            α = rand(elty)
            β = rand(elty)
            mul!(X, D, B)
            mul!(Y, Diagonal(collect(d)), collect(B))
            @test collect(X) ≈ Y
            mul!(X, D, D2)
            mul!(Y, Diagonal(collect(d)), Diagonal(collect(d2)))
            @test collect(X) ≈ Y
            mul!(X, D, adjoint(B))
            mul!(Y, Diagonal(collect(d)), collect(adjoint(B)))
            @test collect(X) ≈ Y
            mul!(X, D, B, α, β)
            mul!(Y, Diagonal(collect(d)), collect(B), α, β)
            @test collect(X) ≈ Y
            mul!(X, D, D2, α, β)
            mul!(Y, Diagonal(collect(d)), Diagonal(collect(d2)), α, β)
            @test collect(X) ≈ Y
            mul!(X, B, D)
            mul!(Y, collect(B), Diagonal(collect(d)))
            @test collect(X) ≈ Y
            mul!(X, B, D, α, β)
            mul!(Y, collect(B), Diagonal(collect(d)), α, β)
            @test collect(X) ≈ Y
            a = AT(rand(elty, n))
            b = AT(rand(elty, n))
            C = Diagonal(d)
            B = Diagonal(b)
            A = Diagonal(a)
            mul!(C, A, B)
            @test collect(C.diag) ≈ collect(A.diag) .* collect(B.diag)
            C_diag = collect(C.diag)
            mul!(C, A, B, α, β)
            @test collect(C.diag) ≈ α * collect(A.diag) .* collect(B.diag) .+ β * C_diag
            a = AT(diagm(rand(elty, n)))
            b = AT(diagm(rand(elty, n)))
            C = Diagonal(d)
            mul!(C, a, b)
            @test collect(C) ≈ Diagonal(collect(a) * collect(b))
            C_coll = collect(C)
            mul!(C, a, b, α, β)
            @test collect(C) ≈ Diagonal(α * collect(a) * collect(b) + β * C_coll)
            a = transpose(AT(diagm(rand(elty, n))))
            b = adjoint(AT(diagm(rand(elty, n))))
            C = Diagonal(d)
            mul!(C, a, b)
            @test collect(C) ≈ Diagonal(collect(a) * collect(b))
            C_coll = collect(C)
            mul!(C, a, b, α, β)
            @test collect(C) ≈ Diagonal(α * collect(a) * collect(b)) + β * C_coll
        end
    end

    @testset "ldiv! + Diagonal" begin
        n = 128
        d = AT(rand(Float32, n))
        D = Diagonal(d)
        b = AT(rand(Float32, n))
        B = AT(rand(Float32, n, n))
        X = AT(zeros(Float32, n, n))
        Y = zeros(Float32, n, n)
        ldiv!(X, D, B)
        ldiv!(Y, Diagonal(collect(d)), collect(B))
        @test collect(X) ≈ Y
        ldiv!(D, B)
        @test collect(B) ≈ collect(X)

        d = ones(Float32, n)
        d[rand(1:n)] = 0
        d = AT(d)
        D = Diagonal(d)
        B = AT(rand(Float32, n, n))

        @test_throws SingularException ldiv!(X, D, B)

        # two-argument version throws SingularException
        @test_throws SingularException ldiv!(D, B)
    end

    @testset "$f" for f in (triu, triu!, tril, tril!)
        @testset "with diagonal $d" for d in -2:2
            A = randn(Float32, 10, 10)
            @test compare(f, AT, A, d)

            A_empty = randn(Float32, 0, 0)
            @test compare(f, AT, A_empty, d)
        end
    end

    @testset "rmul!/lmul! with diagonal and number" begin
        n = 32
        h_d = rand(Float32, n)
        h_D = Diagonal(h_d)
        d = AT(h_d)
        D = Diagonal(d)
        a = rand(Float32)
        rmul!(D, a)
        rmul!(h_D, a)
        @test collect(D) ≈ h_D
        lmul!(a, D)
        lmul!(a, h_D)
        @test collect(D) ≈ h_D
    end
end

@testsuite "linalg/mul!/gemv" (AT, eltypes)->begin
    # rectangular shapes that are not multiples of the tile size, so that every dimension
    # has a partial tile and the inner dimension spans more than one tile
    m, k, n = 33, 17, 5
    # size of the stored array such that f(A) is m×k
    opsize(f, m, k) = f === identity ? (m, k) : (k, m)
    # one type of each kind for the generic kernels, plus those that back-ends pass to a BLAS
    # library (narrow integer products are tested in "linalg/mul!/integer-accumulate")
    mul_eltypes = representative_eltypes(eltypes; keep=(Float64, ComplexF64))

    # vector-matrix
    @testset "$T gemv y := $f(A) * x * a + y * b" for f in (identity, transpose, adjoint), T in mul_eltypes
        y, A, x = rand(T, m), rand(T, opsize(f, m, k)...), rand(T, k)

        # workaround for https://github.com/JuliaLang/julia/issues/35163#issue-584248084
        T <: Integer && (y .%= T(10); A .%= T(10); x .%= T(10))

        @test compare(*, AT, f(A), x)
        @test compare(mul!, AT, y, f(A), x)
        @test compare(mul!, AT, y, f(A), x, Ref(T(4)), Ref(T(5)))
        @test typeof(AT(rand(T, 3, 3)) * AT(rand(T, 3))) <: AbstractVector

        if f !== identity
            @test compare(mul!, AT, rand(T, 2,2), rand(T, 2,1), f(rand(T, 2)))
        end
    end

    # the matvec kernels split a long inner dimension over several work-groups and sum the
    # partial results in a second pass. call them directly, since back-ends with a BLAS
    # would not reach them for these eltypes.
    @testset "$T generic matvec, tA=$tA, $(M)×$(K)" for T in (Float32, ComplexF32), tA in ('N', 'T', 'C'),
                                                          (M, K) in ((5, 0), (3, 1000), (3, 10000), (300, 300))
        T in eltypes || continue
        A, x, y = rand(T, tA == 'N' ? (M, K) : (K, M)), rand(T, K), rand(T, M)
        opA = tA == 'N' ? A : tA == 'T' ? transpose(A) : adjoint(A)

        dy = AT(y)
        GPUArrays.generic_matmatmul!(dy, tA, 'N', AT(A), AT(x), LinearAlgebra.MulAddMul(T(2), T(3)))
        @test collect(dy) ≈ 2 * opA * x + 3 * y

        # β == 0 ignores the contents of C
        dy = AT(fill(T(NaN), M))
        GPUArrays.generic_matmatmul!(dy, tA, 'N', AT(A), AT(x), LinearAlgebra.MulAddMul(T(2), T(0)))
        @test collect(dy) ≈ 2 * opA * x
    end
    @testset "$T generic matvec, $W, uplo=$uplo" for T in (Float32, ComplexF32), W in (Symmetric, Hermitian), uplo in (:U, :L)
        T in eltypes || continue
        n = 600
        A, x, y = rand(T, n, n), rand(T, n), rand(T, n)
        tA = W === Symmetric ? 'S' : 'H'
        uplo === :L && (tA = lowercase(tA))

        dy = AT(y)
        GPUArrays.generic_matmatmul!(dy, tA, 'N', AT(A), AT(x), LinearAlgebra.MulAddMul(T(2), T(3)))
        @test collect(dy) ≈ 2 * W(A, uplo) * x + 3 * y
    end
end

@testsuite "linalg/mul!/gemm" (AT, eltypes)->begin
    m, k, n = 33, 17, 5
    opsize(f, m, k) = f === identity ? (m, k) : (k, m)
    # see "linalg/mul!/gemv"
    mul_eltypes = representative_eltypes(eltypes; keep=(Float64, ComplexF64))

    # matrix-matrix
    @testset "$T gemm C := $f(A) * $g(B) * a + C * b" for f in (identity, transpose, adjoint), g in (identity, transpose, adjoint), T in mul_eltypes
        A, B, C = rand(T, opsize(f, m, k)...), rand(T, opsize(g, k, n)...), rand(T, m, n)

        # workaround for https://github.com/JuliaLang/julia/issues/35163#issue-584248084
        T <: Integer && (A .%= T(10); B .%= T(10); C .%= T(10))

        @test compare(*, AT, f(A), g(B))
        @test compare(mul!, AT, C, f(A), g(B))
        @test compare(mul!, AT, C, f(A), g(B), Ref(T(4)), Ref(T(5)))
        @test typeof(AT(rand(T, 3, 3)) * AT(rand(T, 3, 3))) <: AbstractMatrix
    end
    # large enough for the blocked kernel, with a partial tile in every dimension. these
    # combinations load either operand along either dimension, and conjugate both. (64-bit
    # scalars take the coalesced kernel instead, which Int64 tests where Float64 goes to BLAS.)
    @testset "$T gemm C := $f(A) * $g(B) * a + C * b, large" for (f, g) in ((identity, identity), (transpose, identity), (identity, adjoint), (adjoint, transpose)), T in representative_eltypes(eltypes; keep=(Float64, ComplexF64, Int64))
        M, K, N = 1029, 17, 513
        A, B, C = rand(T, opsize(f, M, K)...), rand(T, opsize(g, K, N)...), rand(T, M, N)
        T <: Integer && (A .%= T(10); B .%= T(10); C .%= T(10))

        @test compare(mul!, AT, C, f(A), g(B), Ref(T(4)), Ref(T(5)))
    end
    # empty inner dimension: C := C * b
    @testset "$T gemm with K == 0" for T in (Float32, Int32)
        T in eltypes || continue
        C = rand(T, m, n)
        @test compare(mul!, AT, C, rand(T, m, 0), rand(T, 0, n), Ref(T(4)), Ref(T(5)))
    end
    @testset "$(complex(T)), $(complex(T)), $T gemm C := A * B * a + C * b" for T in filter(T-><:(T, Real) && <:(T, AbstractFloat), mul_eltypes)
        Tc = complex(T)
        A, B, C = rand(Tc, m, k), rand(T, k, n), rand(Tc, m, n)

        @test compare(*, AT, A, B)
        @test compare(mul!, AT, C, A, B)
        @test compare(mul!, AT, C, A, B, Ref(T(4)), Ref(T(5)))
        @test typeof(AT(rand(Tc, 3, 3)) * AT(rand(T, 3, 3))) <: AbstractMatrix
    end
end

@testsuite "linalg/mul!/strided-views" (AT, eltypes)->begin
    @testset "$T" for T in (Float16, Float32, ComplexF32)
        T in eltypes || continue

        A = rand(T, 4, 3)
        B = rand(T, 4, 5)
        b = rand(T, 4)

        @test compare((A, B) -> view(A, 1:2, :)' * view(B, 1:2, :), AT, A, B)
        @test compare((A, B) -> transpose(view(A, 1:2, :)) * view(B, 1:2, :), AT, A, B)
        @test compare((A, b) -> view(A, 1:2, :)' * view(b, 1:2), AT, A, b)
        @test compare(A -> view(A, 1:2, :)' * view(A, 1:2, :), AT, A)

        A2 = rand(T, 2, 3)
        B2 = rand(T, 2, 5)
        b2 = rand(T, 2)
        @test compare((A, B) -> view(A, 1:2, :)' * B, AT, A, B2)
        @test compare((A, B) -> A' * view(B, 1:2, :), AT, A2, B)
        @test compare((A, b) -> view(A, 1:2, :)' * b, AT, A, b2)
        @test compare((A, b) -> A' * view(b, 1:2), AT, A2, b)

        C = rand(T, 4, 5)
        @test compare(AT, C, A, B) do C, A, B
            mul!(view(C, 1:3, :), view(A, 1:2, :)', view(B, 1:2, :), T(2), T(1))
            C
        end
        @test compare(AT, C, A2, B2) do C, A, B
            mul!(view(C, 1:3, :), A', B, T(2), T(1))
            C
        end

        S = rand(T, 4, 4)
        @test compare((S, B) -> Symmetric(view(S, 1:2, 1:2)) * view(B, 1:2, :), AT, S, B)

        # plain (unwrapped) strided views
        P = rand(T, 5, 5)
        @test compare((A, P) -> view(A, 1:2, :) * view(P, 1:3, 1:4), AT, A, P)

        # non-unit strides (step-range views)
        As = rand(T, 8, 6)
        Bs = rand(T, 6, 10)
        bs = rand(T, 6)
        @test compare((A, B) -> view(A, 1:2:8, :) * view(B, :, 1:2:10), AT, As, Bs)
        @test compare(A -> view(A, 1:2:8, :)' * view(A, 1:2:8, :), AT, As)
        @test compare((A, b) -> view(A, 1:2:8, :) * b, AT, As, bs)
        Cs = rand(T, 8, 5)
        @test compare(AT, Cs, As, Bs) do C, A, B
            mul!(view(C, 1:2:8, :), view(A, 1:2:8, :), view(B, :, 1:2:10), T(2), T(1))
            C
        end
        # storage-level matrix-vector product (public since Julia 1.13) with step-range vectors
        if AT <: AbstractGPUArray
            xs, ys = rand(T, 16), rand(T, 16)
            @testset "$tA" for tA in ('N', 'T', 'C')
                M = tA == 'N' ? As : copy(As')
                opM = tA == 'N' ? M : tA == 'T' ? transpose(M) : M'
                ref = mul!(copy(ys)[1:2:16], opM, xs[1:2:12], T(2), T(1))
                y = AT(ys)
                mul!(view(y, 1:2:16), tA, AT(M), view(AT(xs), 1:2:12), T(2), T(1))
                @test Array(y)[1:2:16] ≈ ref
                @test Array(y)[2:2:16] == ys[2:2:16]
            end
        end

        # reversed columns (negative stride along the second dimension)
        @test compare((A, B) -> view(A, :, 6:-1:1) * view(B, 6:-1:1, :), AT, As, Bs)
        @test compare((A, B) -> A * view(B, :, 10:-1:1), AT, As, Bs)
        @test compare(A -> view(A, :, 6:-1:1)' * A, AT, As)
        Cr = rand(T, 8, 10)
        @test compare(AT, Cr, As, Bs) do C, A, B
            mul!(view(C, :, 10:-1:1), A, B, T(2), T(1))
            C
        end

        # strided destination with contiguous operands
        B3 = rand(T, 3, 5)
        @test compare(AT, C, A2, B3) do C, A, B
            mul!(view(C, 1:2, :), A, B)
            C
        end

        # mismatched destination
        @test_throws DimensionMismatch mul!(AT(rand(T, 1, 5)), view(AT(A), 1:2, :), AT(B3))
    end

    if Float32 in eltypes && ComplexF32 in eltypes
        A = rand(ComplexF32, 4, 3)
        B = rand(Float32, 3, 6)
        @test compare((A, B) -> view(A, 1:2, :) * view(B, :, 1:5), AT, A, B)

        A = rand(Float32, 4, 3)
        B = rand(ComplexF32, 3, 6)
        @test compare((A, B) -> view(A, 1:2, :) * view(B, :, 1:5), AT, A, B)
    end

    if Int16 in eltypes
        A = reshape(Int16.(1:12), 4, 3)
        B = reshape(Int16.(1:20), 4, 5)
        @test compare((A, B) -> view(A, 1:2, :)' * view(B, 1:2, :), AT, A, B)
    end
end

@testsuite "linalg/mul!/integer-accumulate" (AT, eltypes)->begin
    # products must be formed in the wide accumulator type, not the narrow input type, else
    # narrow-integer products overflow.
    gpu = AT <: AbstractGPUArray
    @testset "$Tin -> $Tout" for (Tin, Tout) in ((Int16, Int32), (Int16, Int64), (Int32, Int64))
        Tin in eltypes || continue
        n = 16
        hi = Tin(4) * isqrt(typemax(Tin))       # |a*b| reliably exceeds typemax(Tin)
        rng = (-hi):hi
        A, B, x = rand(rng, n, n), rand(rng, n, n), rand(rng, n)
        dA, dB, dx = AT(A), AT(B), AT(x)

        if gpu || VERSION >= v"1.11"
            C = AT(zeros(Tout, n, n))
            mul!(C, dA, dB)
            @test Array(C) == Tout.(Int64.(A) * Int64.(B))
        end
        if gpu # JuliaLang/LinearAlgebra.jl#1659
            c = AT(zeros(Tout, n))
            mul!(c, dA, dx)
            @test Array(c) == Tout.(Int64.(A) * Int64.(x))
        end
    end
end

# a container-like element type that doesn't promote with its own scalars
struct Duo{T}
    a::T
    b::T
end
Base.zero(::Type{Duo{T}}) where {T} = Duo(zero(T), zero(T))
Base.zero(x::Duo) = zero(typeof(x))
Base.:(+)(x::Duo, y::Duo) = Duo(x.a + y.a, x.b + y.b)
Base.:(*)(x::Duo, y::Number) = Duo(x.a * y, x.b * y)
Base.:(*)(x::Number, y::Duo) = Duo(x * y.a, x * y.b)

@testsuite "linalg/mul!/mixed-eltype" (AT, eltypes)->begin
    # mixed element types that have no common promotion type
    @testset "Duo{$T} * $T" for T in filter(isfloattype, eltypes)
        n = 4
        A = [Duo(T(i), T(2i)) for i in 1:n, _ in 1:n]
        B = T.(reshape(1:n^2, n, n))

        @test Array(AT(A) * AT(B)) == A * B
        @test Array(AT(B) * AT(A)) == B * A

        @testset "$W" for W in (UpperTriangular, LowerTriangular,
                                UnitUpperTriangular, UnitLowerTriangular)
            @test Array(W(AT(B)) * AT(A)) == W(B) * A
            @test Array(AT(A) * W(AT(B))) == A * W(B)
        end
    end
end

# norm promotes to float, so make sure that type is supported
norm_eltypes(eltypes) = filter(T -> in(float(real(T)), eltypes), eltypes)
norm_eltypes_noint8(eltypes) = filter(T -> T !== Int8, norm_eltypes(eltypes))

function pnorm_tests(AT, Ts)
    # the shape of the array only matters in whether it is empty, and integers of any width
    # promote alike; floating-point types each rescale near their own floatmin and floatmax
    float_Ts = representative_eltypes(Ts; keep=filter(isfloattype, Ts))
    some_Ts = representative_eltypes(Ts)
    @testset "$p-norm" for p in Any[0, 0.5, 1, 1.5, 2, Inf, -Inf]
        @testset "$sz x $T" for (sz, Us) in (((2,), float_Ts), ((2, 0), some_Ts)),
                                T in Us
            range = real(T) <: Integer ? (T.(1:10)) : T # prevent integer overflow
            arr = rand(range, sz)
            @test compare(norm, AT, arr, Ref(p))
            @test isrealfloattype(typeof(norm(AT(arr), p)))
            if !isempty(arr) && real(T) <: AbstractFloat && !iszero(p) && !isinf(p)
                # Hit anti-under/overflow rescaling
                @allowscalar arr[1] = floatmax(real(T)) / 2
                @test compare(norm, AT, arr, Ref(p))
                arr .= floatmin(real(T)) * 2
                @test compare(norm, AT, arr, Ref(p))
                # subnormal maximum, whose reciprocal overflows (some back-ends flush
                # subnormals to zero, which makes this input meaningless)
                arr .= floatmin(real(T)) / 8
                if !iszero(Array(AT(arr) ./ 2)[1])
                    @test compare(norm, AT, arr, Ref(p))
                end
                if p > 1 && AT <: AbstractGPUArray
                    # |x|^p a few ulps above zero, where the CPU norm is inaccurate too
                    arr .= real(T)(1.3) * (8 * floatmin(real(T)) * eps(real(T)))^inv(real(T)(p))
                    @test norm(AT(arr), p) ≈ norm(big.(arr), p)
                end
            end
        end
    end
end

@testsuite "linalg/norm" (AT, eltypes)->begin
    pnorm_tests(AT, filter(!iscomplextype, norm_eltypes_noint8(eltypes)))
end

@testsuite "linalg/norm/complex" (AT, eltypes)->begin
    valid_eltypes = norm_eltypes(eltypes)
    pnorm_tests(AT, filter(iscomplextype, norm_eltypes_noint8(eltypes)))
    @testset "subnormal components x $T" for T in filter(T -> T <: Complex{<:AbstractFloat}, valid_eltypes)
        # the magnitude of such an element keeps few bits unless it is scaled up first.
        # Call the generic norm directly, since back-ends may dispatch `norm` to a library.
        R = real(T)
        u = nextfloat(zero(R))
        M = floatmin(R)
        # some back-ends flush subnormal inputs to zero; widen like the norm does. On the
        # CPU, `sum` adds the identical terms below sequentially, losing more than rtol.
        S = promote_type(Float32, R)
        if AT <: AbstractGPUArray && !iszero(Array(AT(fill(u, 1)) .* inv(eps(S)))[1])
            @testset "p=$p" for p in (1.5, 2)
                # correctly rounded: 3u for p=2, where rounding magnitudes first gives 2u
                exact = (4 * (sqrt(big(2)) * u)^p)^inv(big(p))
                @test GPUArrays.generic_norm(AT(fill(T(u, u), 4)), p) == R(exact)
                # a normal norm, from many subnormal elements next to a normal one
                n = 2^16
                a = 7M / 2048
                arr = [T(M); fill(T(a, a), n)]
                exact = (big(M)^p + n * (sqrt(big(2)) * a)^p)^inv(big(p))
                @test GPUArrays.generic_norm(AT(arr), p) ≈ exact rtol=8eps(R)
            end
        end
    end
    @testset "large p x $T" for T in filter(T -> T <: Complex{<:AbstractFloat}, valid_eltypes)
        # |z / norm(z)| rounds away from 1 for these, which a large p blows up
        @testset "$z" for z in (0.77018034f0 + 0.78051925f0im,
                                0.5482193442857201 + 0.4018942609924021im)
            @test compare(norm, AT, fill(T(z), 2), Ref(1e10))
        end
    end
end

@testsuite "linalg/norm/opnorm normalize" (AT, eltypes)->begin
    valid_eltypes = norm_eltypes(eltypes)
    some_eltypes = representative_eltypes(norm_eltypes_noint8(eltypes))

    @testset "$p-opnorm" for p in Any[1, Inf]
        @testset "$sz x $T" for sz in [(2, 0), (2, 3)],
                                T in some_eltypes
            range = real(T) <: Integer ? (T.(1:10)) : T # prevent integer overflow
            mat = rand(range, sz)
            @test compare(opnorm, AT, mat, Ref(p))
            @test isrealfloattype(typeof(opnorm(AT(mat), p)))
        end
    end
    @testset "normalize" begin
        @testset "$T" for T in representative_eltypes(valid_eltypes)
            range = real(T) <: Integer ? (T.(1:10)) : T
            arr = rand(range, 10)
            @test compare(normalize, AT, arr)
            @test compare(normalize, AT, arr, Ref(1))
        end
    end
end

# Wrapped GPU arrays (e.g. SubArray) must also avoid scalar iteration.
function view_norm_tests(AT, Ts)
    @testset "$p-norm(view)" for p in Any[0, 1, 2, Inf]
        @testset "$sz x $T" for sz in [(5,), (5, 5)], T in representative_eltypes(Ts)
            range = real(T) <: Integer ? (T.(1:10)) : T
            arr = rand(range, sz)
            indices = map(d -> 2:d-1, sz)
            @test compare(x -> norm(view(x, indices...), p), AT, arr)
        end
    end
end

@testsuite "linalg/norm/views" (AT, eltypes)->begin
    view_norm_tests(AT, filter(!iscomplextype, norm_eltypes_noint8(eltypes)))
    @testset "normalize(view)" begin
        @testset "$T" for T in representative_eltypes(norm_eltypes(eltypes))
            range = real(T) <: Integer ? (T.(1:10)) : T
            arr = rand(range, 10)
            @test compare(x -> normalize(view(x, 2:9)), AT, arr)
        end
    end
end

@testsuite "linalg/norm/views/complex" (AT, eltypes)->begin
    view_norm_tests(AT, filter(iscomplextype, norm_eltypes_noint8(eltypes)))
end

@testsuite "linalg/NaN_false" (AT, eltypes)->begin
    eltypes = filter(T -> isfloattype(T), eltypes) # only floats have NaN
    if AT <: AbstractGPUArray
        @testset "rmul! / lmul!" for T in eltypes
            y = invoke(rmul!, Tuple{AbstractGPUArray, Number}, adapt(AT, fill(NaN_T(T), 3)), false)
            @test !any(isnan, collect(y))
            y = invoke(lmul!, Tuple{Number, AbstractGPUArray}, false, adapt(AT, fill(NaN_T(T), 3)))
            @test !any(isnan, collect(y))
        end

        @testset "axp{b}y!" for T in eltypes
            y = invoke(axpby!, Tuple{Number, AbstractGPUArray, Number, AbstractGPUArray}, false, adapt(AT, fill(NaN_T(T), 3)), false, adapt(AT, fill(NaN_T(T), 3)))
            @test !any(isnan, collect(y))
            y = invoke(axpy!, Tuple{Number, AbstractGPUArray, AbstractGPUArray}, false, adapt(AT, fill(NaN_T(T), 3)), adapt(AT, rand(T, 3)))
            @test !any(isnan, collect(y))
        end

        @testset "rotate! / reflect!" for T in eltypes
            x, y = invoke(rotate!, Tuple{AbstractGPUArray, AbstractGPUArray, Number, Number}, adapt(AT, fill(NaN_T(T), 3)), adapt(AT, fill(NaN_T(T), 3)), false, false)
            @test !any(isnan, collect(x))
            @test !any(isnan, collect(y))
            x, y = invoke(reflect!, Tuple{AbstractGPUArray, AbstractGPUArray, Number, Number}, adapt(AT, fill(NaN_T(T), 3)), adapt(AT, fill(NaN_T(T), 3)), false, false)
            @test !any(isnan, collect(x))
            @test !any(isnan, collect(y))
        end

        @testset "generic_matmatmul!" for T in eltypes
            y = invoke(GPUArrays.generic_matmatmul!, Tuple{AbstractArray, AbstractArray, AbstractArray, Number, Number}, adapt(AT, fill(NaN_T(T), 3, 3)), adapt(AT, fill(NaN_T(T), 3, 3)), adapt(AT, fill(NaN_T(T), 3, 3)), false, false)
            @test !any(isnan, collect(y))
        end
    end
end

@testsuite "linalg/blas/products" (AT, eltypes)->begin
    @testset "$T" for T in (Float32, ComplexF32)
        T in eltypes || continue
        A = rand(T, 5, 3)
        S, R = rand(T, 4, 4), rand(T, 4, 4)

        @testset "syrk/herk" begin
            @test compare(A -> A' * A, AT, A)
            @test compare(A -> A * A', AT, A)
            @test compare(A -> transpose(A) * A, AT, A)
            @test compare(A -> A * transpose(A), AT, A)
            @test compare((C, A) -> mul!(C, A', A, T(2), false), AT, rand(T, 3, 3), A)
            @test compare((C, A) -> mul!(C, A', A, T(2), T(3)), AT, rand(T, 3, 3), A)
        end

        @testset "triangular * triangular" begin
            @test compare((S, R) -> LowerTriangular(S) * UpperTriangular(R), AT, S, R)
            @test compare((S, R) -> UpperTriangular(S) * LowerTriangular(R), AT, S, R)
            @test compare((S, R) -> UpperTriangular(S) * UpperTriangular(R)', AT, S, R)
            @test compare((S, R) -> UpperTriangular(S)' * UpperTriangular(R), AT, S, R)
            @test compare((S, R) -> LowerTriangular(S)' * LowerTriangular(R), AT, S, R)
            @test compare((S, R) -> LowerTriangular(S) * transpose(LowerTriangular(R)), AT, S, R)
            @test compare((S, R) -> mul!(similar(S), UpperTriangular(S), LowerTriangular(R)), AT, S, R)
        end

        @testset "triangular * wrapped matrix" begin
            @test compare((S, R) -> UpperTriangular(S) * R', AT, S, R)
            @test compare((S, R) -> R' * LowerTriangular(S), AT, S, R)
            @test compare((S, R) -> UnitUpperTriangular(S) \ transpose(R), AT, S, R)
        end

        @testset "scalars" begin
            # integer scalars are converted to the eltype, wider ones are not (so computing
            # with them needs a device that supports Float64)
            B = rand(T, 3, 5)
            @test compare((C, A, B) -> mul!(C, A, B, 2, 3), AT, rand(T, 4, 5), rand(T, 4, 3), B)
            if Float64 in eltypes
                @test compare((C, A, B) -> mul!(C, A, B, 2.0, 3.0), AT, rand(T, 4, 5), rand(T, 4, 3), B)
            end
            @test compare((C, A) -> mul!(C, A', A, 2, 0), AT, rand(T, 3, 3), rand(T, 4, 3))
            @test_throws DimensionMismatch mul!(AT(rand(T, 4, 6)), AT(rand(T, 4, 3)), AT(B))
        end

        @testset "empty operands" begin
            E, e, W = rand(T, 0, 0), rand(T, 0), rand(T, 0, 3)
            @test compare((E, e) -> UpperTriangular(E) \ e, AT, E, e)
            @test compare((E, W) -> UpperTriangular(E) \ W, AT, E, W)
            @test compare((E, W) -> W' / LowerTriangular(E), AT, E, W)
            @test compare((E, e) -> UpperTriangular(E) * e, AT, E, e)
            @test compare((E, W) -> UpperTriangular(E) * W, AT, E, W)
            @test compare((E, W) -> W' * UpperTriangular(E), AT, E, W)
            @test compare((E, e) -> E * e, AT, E, e)
            @test compare(W -> W' * W, AT, W)
            @test compare(W -> W * W', AT, W)
            @test compare((E, W) -> Symmetric(E) * W, AT, E, W)
            @test compare(E -> LowerTriangular(E) * UpperTriangular(E), AT, E)
        end
    end
end

@testsuite "linalg/blas/blas1" (AT, eltypes)->begin
    @testset "$T, $(isnothing(rows) ? "dense" : "rows $rows")" for T in (Float32, Float64, ComplexF32), rows in (nothing, 3:8, 1:2:12, 12:-2:1)
        T in eltypes || continue
        v(x) = isnothing(rows) ? x : view(x, rows)
        n = 6
        x, y = rand(T, 2n), rand(T, 2n)
        if isnothing(rows)
            x, y = x[1:n], y[1:n]
        end

        @test compare(x -> rmul!(v(x), T(2)), AT, x)
        @test compare((x, y) -> dot(v(x), v(y)), AT, x, y)
        @test compare((x, y) -> v(x)' * v(y), AT, x, y)
        T <: Complex && @test compare((x, y) -> transpose(v(x)) * v(y), AT, x, y)
        @test compare(x -> norm(v(x)), AT, x)
        @test compare(x -> norm(v(x), 1), AT, x)
        @test compare(x -> LinearAlgebra.BLAS.asum(v(x)), AT, x)
        @test compare((x, y) -> axpy!(T(2), v(x), v(y)), AT, x, y)
        @test compare((x, y) -> axpby!(T(2), v(x), T(3), v(y)), AT, x, y)
        s = T <: Complex ? T(0.8im) : T(0.8)
        c = real(T)(0.6)
        @test compare((x, y) -> rotate!(v(x), v(y), c, s), AT, x, y)
        @test compare((x, y) -> reflect!(v(x), v(y), c, s), AT, x, y)

        @test_throws DimensionMismatch dot(v(AT(x)), AT(rand(T, n + 1)))
        @test_throws DimensionMismatch axpy!(T(1), v(AT(x)), AT(rand(T, n + 1)))
    end

    @testset "operands of different shapes, $T" for T in (Float32, ComplexF32)
        T in eltypes || continue
        A, x = rand(T, 4, 3), rand(T, 6)
        @test compare((A, x) -> axpy!(T(2), view(A, 1:2, :), x), AT, A, x)
        @test compare((x, A) -> axpy!(T(2), x, view(A, 1:2, :)), AT, x, A)
        @test compare((A, x) -> axpby!(T(2), view(A, 1:2, :), T(3), x), AT, A, x)
        @test compare((A, x) -> axpby!(T(2), view(A, 1:2, :), false, x), AT, A, x)
    end

    @testset "columns of a padded matrix" begin
        T = Float32
        T in eltypes || return
        v(A) = view(A, 1:2, :)
        A, B = rand(T, 4, 3), rand(T, 4, 3)
        @test compare(A -> rmul!(v(A), T(2)), AT, A)
        @test compare(A -> norm(v(A)), AT, A)
        @test compare((A, B) -> dot(v(A), v(B)), AT, A, B)
    end

    @testset "dot of wrapped arrays, $T" for T in (Float32, ComplexF32, Float16, Int64)
        T in eltypes || continue
        A, B = rand(T, 4, 6), rand(T, 4, 6)
        @test compare((A, B) -> dot(A', B'), AT, A, B)
        @test compare((A, B) -> dot(A, B[:, 1:3][:]), AT, A[:, 1:3], B)
        @test compare(A -> (r = Base.ReshapedArray(A, (3, 8), ()); dot(r, r)), AT, A)
        @test compare((A, B) -> dot(PermutedDimsArray(A, (2, 1)), PermutedDimsArray(B, (2, 1))), AT, A, B)
        @test compare((A, B) -> dot(PermutedDimsArray(A, (2, 1)), copy(B')), AT, A, B)
        @test compare((A, B) -> dot(view(A, 1:2:3, :), view(B, 1:2:3, :)), AT, A, B)
        @test compare((A, B) -> dot(transpose(A), transpose(B)), AT, A, B)
        @test compare((A, B) -> dot(A', copy(B')), AT, A, B)

        S, R = rand(T, 4, 4), rand(T, 4, 4)
        @test compare((S, R) -> dot(UpperTriangular(S), UpperTriangular(R)), AT, S, R)
        @test compare((S, R) -> dot(UnitLowerTriangular(S), R), AT, S, R)
        @test compare((S, R) -> dot(S, LowerTriangular(R)), AT, S, R)
        @test compare((S, R) -> dot(UpperTriangular(S), LowerTriangular(R)), AT, S, R)
        @test compare((S, R) -> dot(Symmetric(S), Symmetric(R, :L)), AT, S, R)
        @test compare((S, R) -> dot(Symmetric(S), R), AT, S, R)
        @test compare((S, R) -> dot(Hermitian(S), Hermitian(R, :L)), AT, S, R)
        # dot of two Hermitian matrices is real; since Julia 1.11 its type is real too
        # (e.g. Float32, not ComplexF32). Match that type, also for empty matrices.
        H(S) = Hermitian(AT(S))
        @test typeof(dot(H(S), H(R))) == typeof(dot(Hermitian(S), Hermitian(R)))
        # Julia 1.11's own dot of empty Symmetric or Hermitian matrices throws a BoundsError
        # (fixed by JuliaLang/LinearAlgebra.jl#1494 in 1.12), so only check our implementation.
        AT <: AbstractGPUArray &&
            @test dot(H(S[1:0, 1:0]), H(R[1:0, 1:0])) === zero(typeof(dot(Hermitian(S), Hermitian(R))))

        d, e = rand(T, 4), rand(T, 4)
        @test_throws DimensionMismatch dot(Diagonal(AT(d)), AT(rand(T, 16, 1)))
        @test compare((d, e) -> dot(Diagonal(d), Diagonal(e)), AT, d, e)
        @test compare((d, S) -> dot(Diagonal(d), S), AT, d, S)
        @test compare((d, S) -> dot(S, Diagonal(d)), AT, d, S)
        @test compare((d, S) -> dot(Diagonal(d), UpperTriangular(S)), AT, d, S)
        @test compare((d, S) -> dot(Symmetric(S), Diagonal(d)), AT, d, S)

        x, y = rand(T, 12), rand(T, 12)
        @test compare((x, y) -> dot(view(x, 1:2:12), view(y, 1:2:12)), AT, x, y)
        @test compare((x, y) -> dot(view(x, 12:-2:1), y[1:6]), AT, x, y)
    end
    if Bool in eltypes
        @test compare(B -> dot(Hermitian(B), Hermitian(B)), AT, rand(Bool, 4, 4))
    end

    @testset "Givens rotations" begin
        T = ComplexF32 in eltypes ? ComplexF32 : Float32
        T in eltypes || return
        A = rand(T, 5, 4)
        G, _ = givens(A[1, 1], A[3, 1], 1, 3)
        @test compare(A -> lmul!(G, A), AT, A)
        G, _ = givens(A[1, 1], A[1, 2], 2, 4)
        @test compare(A -> rmul!(A, G), AT, A)
    end
end

@testsuite "linalg/blas/extensions" (AT, eltypes)->begin
    @testset "$T" for T in (Float32, ComplexF32)
        T in eltypes || continue
        A = rand(T, 5, 3)
        S, R = rand(T, 4, 4), rand(T, 4, 4)

        @testset "geam" begin
            @test compare((S, R) -> S + R', AT, S, R)
            @test compare((S, R) -> S - transpose(R), AT, S, R)
            @test compare((S, R) -> R' - S, AT, S, R)
            @test compare((S, R) -> S' + R', AT, S, R)
            @test compare((S, R) -> transpose(S) - R', AT, S, R)
            @test compare(A -> transpose!(similar(A, 3, 5), A), AT, A)
            @test compare(A -> adjoint!(similar(A, 3, 5), A), AT, A)
            @test compare((S, R) -> S + R', AT, rand(T, 4, 0), rand(T, 0, 4))
            # the result has a wider eltype than the operands
            @test compare((S, R) -> S + R', AT, rand(Bool, 4, 4), rand(Bool, 4, 4))
            @test compare((S, R) -> S - transpose(R), AT, rand(Bool, 4, 4), rand(Bool, 4, 4))
        end

        @testset "Diagonal" begin
            d = rand(T, 5) .+ 1
            @test compare((d, A) -> Diagonal(d) * A, AT, d, A)
            @test compare((d, A) -> A' * Diagonal(d), AT, d, A)
            @test compare((d, A) -> lmul!(Diagonal(d), A), AT, d, A)
            @test compare((d, A) -> rmul!(copy(A'), Diagonal(d)), AT, d, A)
            @test compare((d, A) -> copy(lmul!(Diagonal(d[1:3]), A')), AT, d, A)
            @test compare((d, A) -> copy(lmul!(Diagonal(d[1:3]), transpose(A))), AT, d, A)
            @test compare((d, A) -> copy(rmul!(A', Diagonal(d))), AT, d, A)
            @test compare((d, A) -> copy(rmul!(transpose(A), Diagonal(d))), AT, d, A)
            @test compare(d -> inv(Diagonal(d)).diag, AT, d)
            @test compare((d, A) -> A' / Diagonal(d), AT, d, A)
            @test compare((d, A) -> rdiv!(copy(A'), Diagonal(d)), AT, d, A)
            @test Array(Diagonal(AT(d))) == Matrix(Diagonal(d))
            @test compare((e, W) -> Diagonal(e) * W, AT, rand(T, 0), rand(T, 0, 3))
            @test compare((x, e) -> rdiv!(x, Diagonal(e)), AT, rand(T, 3), rand(T, 1) .+ 1)
            @test compare((x, e) -> x / Diagonal(e), AT, rand(T, 3), rand(T, 1) .+ 1)
        end
    end
end

@testsuite "linalg/qr" (AT, eltypes)->begin
    # back-ends with a vendor QR (`qr!` of their arrays) only factor BLAS eltypes, and only solve
    # tall and square problems (JuliaGPU/CUDA.jl#1458): test the rest where the generic QR is used
    vendor = which(qr!, Tuple{typeof(AT(zeros(Float32, 1, 1)))}).module ∉ (LinearAlgebra, GPUArrays)
    # older LAPACKs (Julia 1.10's) reject the QR of a matrix with no rows, which the CPU results need
    cpu_empty = try qr(zeros(Float32, 0, 1)); true catch; false end
    testable((m, n)) = m * n > 0 || (!vendor && (cpu_empty || m == n))

    # Float32 and ComplexF32 for the BLAS eltypes, Float16 and ComplexF16 for the others (every
    # eltype compiles all kernels again, which dominates the time of these tests)
    @testset "$T" for T in (Float16, ComplexF16, Float32, ComplexF32)
        T in eltypes || continue
        vendor && !(T <: LinearAlgebra.BlasFloat) && continue
        # tall, square, wide, a single row or column, and empty
        shapes = test_shapes(T, ((6, 4), (4, 4), (4, 6), (1, 3), (3, 1), (1, 1), (0, 3), (3, 0), (0, 0)),
                                ((6, 4), (4, 4), (4, 6)))
        @testset "$(m)×$(n)" for (m, n) in filter(testable, shapes)
            # a scaled perturbation of the identity, well conditioned for the narrow eltypes
            A = rand(T, m, n) ./ T(2 * max(m, n, 1))
            A[diagind(A)] .+= 2
            B, C = rand(T, m, 2), rand(T, 2, m)

            # the factors, which match LinearAlgebra's, and what they reconstruct
            @test compare(A -> qr(A).R, AT, A)
            @test compare(A -> Matrix(qr(A).Q), AT, A)
            @test compare(A -> Matrix{complex(T)}(qr(A).Q), AT, A)
            @test compare(A -> qr(A).Q * I, AT, A)
            @test compare(A -> qr(A).Q * (2im * I), AT, A)
            @test compare(A -> (F = qr(A); F.Q * F.R), AT, A)
            @test compare(A -> (Q = qr(A).Q; Q * Q'), AT, A)
            @test compare(A -> qr!(A, NoPivot()).R, AT, A)

            # products with Q and its adjoint, from either side, of matrices and vectors, also
            # of complex ones with real factorizations and of ones with only `n` rows (padded)
            @test compare((A, B) -> qr(A).Q * B, AT, A, B)
            @test compare((A, B) -> qr(A).Q' * B, AT, A, B)
            @test compare((A, b) -> qr(A).Q' * b, AT, A, B[:, 1])
            @test compare((A, C) -> C * qr(A).Q, AT, A, C)
            @test compare((A, C) -> C * qr(A).Q', AT, A, C)
            @test compare((A, B) -> lmul!(qr(A).Q, view(B, :, 2:2)), AT, A, B)
            m > n && @test compare((A, B) -> qr(A).Q * B, AT, A, B[1:n, :])

            if AT <: AbstractGPUArray
                dA = AT(A)
                # in place, also through the one-argument and `blocksize` methods
                for factor! in (A -> qr!(A, NoPivot()), qr!,
                                (T <: LinearAlgebra.BlasFloat ? (A -> qr!(A, NoPivot(); blocksize=2),) : ())...)
                    dA = AT(A)
                    F = factor!(dA)
                    @test F.factors === dA
                    @test Array(F.Q * F.R) ≈ A
                end

                # results stay on the device
                F = qr(AT(A))
                @test F.factors isa AT
                @test F.Q * AT(B) isa AT
                # (the CPU `Q` of BLAS eltypes is a `QRCompactWYQ`, whose adjoint has no in-place
                # product with a complex matrix)
                @test Array(lmul!(F.Q', AT(complex.(B)))) ≈ qr(A).Q' * complex.(B)
                @test convert(typeof(dA), F.Q) isa typeof(dA)
                @test Array(convert(typeof(dA), F.Q)) ≈ Matrix(qr(A).Q)
                @test typeof(dA)(F.Q) isa typeof(dA)
                @test Array(typeof(dA)(F.Q)) ≈ Matrix(qr(A).Q)

                # least squares (tall), exact (square), and minimum norm (wide) solutions,
                # compared with `A \ b` (LinearAlgebra's QR of BLAS eltypes cannot solve wide
                # problems), also for complex right-hand sides of real factorizations
                if m > 0 && n > 0 && (!vendor || m >= n)
                    for b in (T <: Real ? (B[:, 1], B, complex.(B)) : (B[:, 1], B))
                        db = AT(b)
                        x = F \ db
                        @test x isa AT
                        @test Array(x) ≈ A \ b
                        @test Array(db) == b
                    end
                    # (and wrappers that aren't strided)
                    x = F \ transpose(AT(C))
                    @test x isa AT
                    @test Array(x) ≈ A \ transpose(C)
                end
            end

            # views and wrappers of the input
            @test compare(A -> qr(view(A, 1:m, 1:max(n - 1, 0))).R, AT, A)
            @test compare(A -> qr(transpose(A)).R, AT, A)
        end

        # a zero column, which needs no reflection
        A = rand(T, 5, 3)
        A[:, 1] .= 0
        @test compare(A -> (F = qr(A); F.Q * F.R), AT, A)
        @test compare(A -> (Q = qr(A).Q; Q' * Q), AT, A)

        if AT <: AbstractGPUArray
            # in place on a strided view (whose columns LAPACK would need to be contiguous)
            H = rand(T, 10, 3)
            dH = AT(H)
            V = view(dH, 2:2:10, :)
            F = qr!(V, NoPivot())
            @test F.factors === V
            @test Array(F.Q * F.R) ≈ H[2:2:10, :]
            @test Array(F.Q' * AT(H[2:2:10, :]))[1:3, :] ≈ Array(F.R)
            @test Array(dH)[1:2:9, :] == H[1:2:9, :]

            # products with strided views, which vendor libraries can't take (AMDGPU.jl's methods
            # for its arrays pass them on, so test these where GPUArrays implements the products)
            if !vendor
                F = qr(AT(H[1:5, :]))
                Qh = Array(F.Q * I)
                K = rand(T, 10, 4)
                dK = AT(K)
                @test Array(lmul!(F.Q', view(dK, 2:2:10, :))) ≈ Qh' * K[2:2:10, :]
                @test Array(dK)[1:2:9, :] == K[1:2:9, :]
                @test Array(lmul!(F.Q, view(dK, 1:2:9, 1))) ≈ Qh * K[1:2:9, 1]
                L = rand(T, 4, 10)
                dL = AT(L)
                @test Array(rmul!(view(dL, :, 2:2:10), F.Q')) ≈ L[:, 2:2:10] * Qh'
                @test Array(dL)[:, 1:2:9] == L[:, 1:2:9]
            end

            F = qr(AT(H))
            @test_throws DimensionMismatch F.Q * AT(zeros(T, 9))
            @test_throws DimensionMismatch F \ AT(zeros(T, 9))

            # negative entries and complex phases
            A = T[1 -2; 3 4; -5 6]
            T <: Complex && (A .+= T(im) .* T[2 1; -1 3; 4 -2])
            F = qr(AT(A))
            @test Array(F.Q * F.R) ≈ A
            b = T[1, -2, 3]
            @test Array(F.Q * AT(b)) ≈ Array(F.Q * I) * b

            # the square Q, also from the left and by copying, which stays on the device
            for Q in (F.Q, F.Q')
                Qh = Array(Q * I)
                for (result, expected) in ((copy(Q), Qh), (I * Q, Qh), (2 * Q, 2 * Qh), ((2im * I) * Q, 2im * Qh))
                    @test result isa AT
                    @test Array(result) ≈ expected
                end
            end

            # a column times the 1×1 Q of a single row
            if !vendor
                Q1 = qr(AT(T <: Real ? T[2 3] : T[2+im 3])).Q
                for Q in (Q1, Q1')
                    @test Array(rmul!(AT(T[5, -1, 2]), Q)) ≈ T[5, -1, 2] .* Array(Q * I)[1]
                end
            end

            # LAPACK's routines, which back-ends with a vendor library implement, with a given
            # `τ`, and with fewer reflectors than the factorization has
            if T <: LinearAlgebra.BlasFloat
                A = rand(T, 6, 4)
                A[diagind(A)] .+= 2
                dA, dτ = AT(A), AT(zeros(T, 4))
                Ah, τh = LinearAlgebra.LAPACK.geqrf!(copy(A))
                @test LinearAlgebra.LAPACK.geqrf!(dA, dτ) === (dA, dτ)
                @test Array(dA) ≈ Ah
                @test Array(dτ) ≈ τh
                B = rand(T, 6, 2)
                for trans in ('N', T <: Real ? 'T' : 'C')
                    expected = LinearAlgebra.LAPACK.ormqr!('L', trans, Ah, τh[1:2], copy(B))
                    @test Array(LinearAlgebra.LAPACK.ormqr!('L', trans, dA, AT(Array(dτ)[1:2]), AT(B))) ≈ expected
                end
            end

            # a column with nothing below the diagonal, where the signs can differ from LAPACK's
            D = T[2 0; 0 3; 0 0]
            F = qr(AT(D))
            @test Array(F.Q * F.R) ≈ D
            Qh = Array(F.Q * I)
            @test Qh' * Qh ≈ I

            # empty solves
            if !vendor
                for (m, n) in ((0, 3), (3, 0), (0, 0)), b in (zeros(T, m), zeros(T, m, 2))
                    x = qr(AT(zeros(T, m, n))) \ AT(b)
                    @test x isa AT
                    @test size(x) == (n, size(b)[2:end]...)
                    @test eltype(x) == T
                end
            end
        end
    end
end
