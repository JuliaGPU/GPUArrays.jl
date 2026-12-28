@kernel function cartesian_iter(res, A)
    i = @index(Global, Cartesian)
    res[i] = A[i]
end

@kernel function clmap!(f, out, b)
    i = @index(Global, Linear) # get the kernel index it gets scheduled on
    out[i] = f(b[i])
end

@kernel function ntuple_test(result, ::Val{N}) where N
    result[1] = ntuple(Val(N)) do i
        Float32(i) * 77f0
    end
end

@kernel function ntuple_closure(result, ::Val{N}, testval) where N
    result[1] = ntuple(Val(N)) do i
        Float32(i) * testval
    end
end

@testsuite "base" (AT, eltypes)->begin
    if AT <: AbstractGPUArray
        @testset "storage" begin
          x = AT(rand(Float32, 10))
          @test GPUArrays.storage(x) isa GPUArrays.DataRef
          GPUArrays.unsafe_free!(x)
        end
    end

    @testset "issorted" begin
        # basic sorted / unsorted
        @test compare(issorted, AT, [1, 2, 3, 4])
        @test compare(x -> !issorted(x), AT, [1, 3, 2, 4])

        # reverse ordering
        @test compare(x -> issorted(x; rev = true), AT, [4, 3, 2, 1])
        @test compare(x -> !issorted(x; rev = true), AT, [1, 2, 3])

        # custom lt
        @test compare(x -> issorted(x; lt = >), AT, [3, 2, 1])
        @test compare(x -> !issorted(x; lt = >), AT, [1, 2, 3])

        # by = abs
        @test compare(x -> issorted(x; by = abs), AT, [-1, -2, -3])
        @test compare(x -> !issorted(x; by = abs), AT, [-1, -3, -2])

        # order keyword normalization
        @test compare(
            x -> issorted(x; order = Base.Order.Reverse),
            AT,
            [3, 2, 1],
        )

        @test compare(
            x -> !issorted(x; order = Base.Order.Reverse),
            AT,
            [1, 2, 3],
        )

        # edge cases
        @test compare(issorted, AT, Int[])
        @test compare(issorted, AT, [42])

        # unsupported custom orderings
        AT <: AbstractGPUArray && @testset "unsupported orderings" begin
            x = AT([1, 2, 3])
            @test_throws ArgumentError issorted(
                x;
                order = Base.Order.By(identity),
            )
        end
    end

    @testset "copy!" begin
        for (dst, src,) in (
                            (rand(Float32, (10,)),   rand(Float32, (10,))),   # vectors
                            (rand(Float32, (10,20)), rand(Float32, (10,20))), # multidim
                            )
            dst = AT(dst)
            src = AT(src)

            copy!(dst, src)
            @test dst == src
        end
        @testset "copy! with differently sized vectors will resize the dst" begin
            dst = AT(rand(Float32, (5,)))
            src = AT(rand(Float32, (10,)))
            copy!(dst, src)
            @test length(dst) == 10
            @test dst == src

            dst = AT(rand(Float32, (10,)))
            src = AT(rand(Float32, (5,)))
            copy!(dst, src)
            @test length(dst) == 5
            @test dst == src
        end

        @testset "copy! with differently sized higher dim arrays will error." begin
            dst = AT(rand(Float32, (10, 1)))
            src = AT(rand(Float32, (5, 1)))
            @test_throws Exception copy!(dst, src)
            @test_throws Exception copy!(src, dst)
        end
    end

    @testset "copyto!" begin
        x = fill(0f0, 1)
        y = rand(Float32, 1)
        a = AT(x)
        copyto!(x, 1:1, y, 1:1)
        copyto!(a, 1:1, y, 1:1)
        @test x == Array(a)

        x = fill(0f0, 10)
        y = rand(Float32, 20)
        a = AT(x)
        b = AT(y)
        r1 = 1:7
        r2 = 11:17
        copyto!(x, r1, y, r2)
        copyto!(a, r1, b, r2)
        @test x == Array(a)

        x = fill(0f0, (10, 10))
        y = rand(Float32, (20, 10))
        a = AT(x)
        b = AT(y)
        r1 = CartesianIndices((1:7, 3:8))
        r2 = CartesianIndices((4:10, 3:8))
        copyto!(x, r1, y, r2)
        copyto!(a, r1, b, r2)
        @test x == Array(a)
        r2 = CartesianIndices((4:11, 3:8))
        @test_throws ArgumentError copyto!(a, r1, b, r2)

        r2 = CartesianIndices((4:10, 3:8))
        x2 = fill(0f0, (10, 10))
        copyto!(x2, r1, b, r2)
        @test x2 == x

        fill!(a, 0f0)
        copyto!(a, r1, y, r2)
        @test Array(a) == x

        x = fill(0f0, (10,))
        y = rand(Float32, (20,))
        a = AT(x)
        b = AT(y)
        r1 = CartesianIndices((1:7,))
        r2 = CartesianIndices((4:10,))
        copyto!(x, r1, y, r2)
        copyto!(a, r1, b, r2)
        @test x == Array(a)
        r2 = CartesianIndices((4:11,))
        @test_throws ArgumentError copyto!(a, r1, b, r2)

        x = fill(0f0, (10,))
        y = rand(Float32, (20,))
        a = AT(x)
        b = AT(y)
        r1 = 1:7
        r2 = 4:10
        copyto!(x, r1, y, r2)
        copyto!(a, r1, b, r2)
        @test x == Array(a)

        x = fill(0f0, (10,))
        y = fill(1f0, (10,))
        a = AT(x)
        b = AT(y)
        copyto!(a, b)
        @test Float32.(y) == Array(a)

        # wrapped gpu array to wrapped gpu array
        x = rand(Float32, 4, 4)
        a = AT(x)
        b = view(a, 2:3, 2:3)
        c = AT{eltype(b)}(undef, size(b))
        copyto!(c, b)
        @test Array(c) == Array(b)

        # wrapped gpu array to cpu array
        z = Array{eltype(b)}(undef, size(b))
        copyto!(z, b)
        @test z == Array(b)

        # cpu array to wrapped gpu array
        copyto!(b, z)

        # bug in copyto!
        ## needless N type parameter
        @test compare((x,y)->copyto!(y, selectdim(x, 2, 1)), AT, ones(Float32, 2, 2, 2), zeros(Float32, 2, 2))
        ## inability to copyto! smaller destination
        ## (this was broken on Julia <1.5)
        @test compare((x,y)->copyto!(y, selectdim(x, 2, 1)), AT, ones(Float32, 2, 2, 2), zeros(Float32, 3, 3))

        if (Float32 in eltypes && Float64 in eltypes)
            # mismatched types
            let src = rand(Float32, 4)
                dst = AT{Float64}(undef, size(src))
                copyto!(dst, src)
                @test Array(dst) == src
            end
            let dst = Array{Float64}(undef, 4)
                src = AT(rand(Float32, size(dst)))
                copyto!(dst, src)
                @test Array(src) == dst
            end
        end

        # from a `BitArray`, without scalar indexing (#836)
        let src = BitVector([true, false, true, true, false])
            dst = AT{Bool}(undef, length(src))
            copyto!(dst, src)
            @test Array(dst) == src

            dst = AT(fill(false, 7))
            copyto!(dst, 2, src, 3, 2)
            @test Array(dst) == [false, true, true, false, false, false, false]

            src = BitMatrix([true false; false true])
            dst = AT{Bool}(undef, 2, 2)
            copyto!(dst, src)
            @test Array(dst) == src
        end
        if Float32 in eltypes
            let src = BitVector([true, false, true])
                dst = AT{Float32}(undef, 3)
                copyto!(dst, src)
                @test Array(dst) == Float32[1, 0, 1]
            end
        end

        # to a `BitArray`
        let src = AT([true, false, true, true, false])
            dst = falses(5)
            copyto!(dst, src)
            @test dst == Array(src)

            dst = falses(7)
            copyto!(dst, 2, src, 3, 2)
            @test dst == [false, true, true, false, false, false, false]

            src = AT([true false; false true])
            dst = falses(2, 2)
            copyto!(dst, src)
            @test dst == Array(src)
        end
        if Float32 in eltypes
            let src = AT(Float32[1, 0, 1])
                dst = falses(3)
                copyto!(dst, src)
                @test dst == [true, false, true]
            end
        end
    end

    @testset "copyto! between overlapping views" begin
        # (large enough for a GPU to overwrite elements before all of them are read)
        a = rand(Float32, 512, 512)
        @test compare(a -> copyto!(a, view(a, 512:-1:1, :)), AT, a)
        @test compare(a -> (copyto!(view(a, 512:-1:1, :), a); a), AT, a)
        @test compare(a -> (copyto!(view(a, 2:512, :), view(a, 1:511, :)); a), AT, a)
    end

    @testset "copyto! of blocks" begin
        # every combination of host and device operands, against Base on `Array`s
        function test_block(dst, Rdst, src, Rsrc)
            expected = copyto!(copy(dst), Rdst, src, Rsrc)
            for (d, s) in ((AT(dst), AT(src)), (AT(dst), src), (dst, AT(src)))
                d = copy(d)
                copyto!(d, Rdst, s, Rsrc)
                Array(d) == expected || return false
            end
            return true
        end
        x = zeros(Float32, 6, 7, 8)
        y = rand(Float32, 6, 7, 8)

        # contiguous and non-contiguous blocks, on either side
        @test test_block(x, CartesianIndices((1:6, 1:7, 2:3)), y, CartesianIndices((1:6, 1:7, 5:6)))
        @test test_block(zeros(Float32, 8, 7, 8), CartesianIndices((2:7, 1:7, 2:3)), y, CartesianIndices((1:6, 1:7, 5:6)))
        @test test_block(x, CartesianIndices((1:6, 1:7, 5:6)), rand(Float32, 8, 7, 8), CartesianIndices((2:7, 1:7, 2:3)))
        @test test_block(x, CartesianIndices((2:5, 3:4, 2:3)), y, CartesianIndices((1:4, 4:5, 6:7)))

        # a single index in a leading dimension makes a strided plane
        @test test_block(x, CartesianIndices((1:1, 1:7, 1:8)), y, CartesianIndices((6:6, 1:7, 1:8)))
        @test test_block(x, CartesianIndices((1:6, 3:3, 1:8)), y, CartesianIndices((1:6, 4:4, 1:8)))

        # stepped and reversed ranges
        @test test_block(x, CartesianIndices((1:3, 1:7, 1:8)), y, CartesianIndices((1:2:6, 1:7, 1:8)))
        @test test_block(x, CartesianIndices((2:2:6, 1:2:7, 1:8)), y, CartesianIndices((1:3, 1:4, 1:8)))
        @test test_block(x, CartesianIndices((1:6, 1:7, 1:8)), y, CartesianIndices((6:-1:1, 1:7, 8:-1:1)))
        @test test_block(zeros(Float32, 10), CartesianIndices((1:5,)), rand(Float32, 10), CartesianIndices((1:2:10,)))

        # overlapping blocks of the same array
        let a = AT(copy(y)), Ra = CartesianIndices((2:6, 1:7, 1:8)), Rb = CartesianIndices((1:5, 1:7, 1:8))
            copyto!(a, Ra, a, Rb)
            @test Array(a) == copyto!(copy(y), Ra, copy(y), Rb)
        end

        # views as device operands
        let a = AT(copy(y)), v = view(a, 2:5, :, 3:6)
            h = zeros(Float32, 4, 7, 4)
            copyto!(h, CartesianIndices(h), v, CartesianIndices(v))
            @test h == y[2:5, :, 3:6]
            copyto!(v, CartesianIndices((1:2, 1:7, 1:4)), x, CartesianIndices((1:2:4, 1:7, 1:4)))
            @test Array(a)[2:3, :, 3:6] == x[1:2:4, :, 1:4]
        end

        R = CartesianIndices((1:2, 1:2, 1:2))
        @test_throws ArgumentError copyto!(AT(x), R, AT(y), CartesianIndices((1:2, 1:2, 1:3)))
        @test_throws ArgumentError copyto!(AT(x), R, y, CartesianIndices((1:2, 1:2, 1:3)))
        @test_throws BoundsError copyto!(AT(x), R, AT(y), CartesianIndices((6:7, 1:2, 1:2)))
        @test_throws BoundsError copyto!(x, CartesianIndices((6:7, 1:2, 1:2)), AT(y), R)
        @test copyto!(AT(x), CartesianIndices((1:0, 1:2, 1:2)), y, CartesianIndices((1:0, 1:2, 1:2))) isa AT

        # element types are converted on the host, so they don't need to be valid on the GPU
        let d = AT(zeros(Int, 4, 4)), R = CartesianIndices((1:2, 1:4))
            copyto!(d, R, fill(big(7), 4, 4), R)
            @test Array(d) == [fill(7, 2, 4); zeros(Int, 2, 4)]
            @test_throws InexactError copyto!(d, R, fill(1.5, 4, 4), R)
        end

        if (Float32 in eltypes && Float64 in eltypes)
            let Rdst = CartesianIndices((2:4, 1:7, 1:2)), Rsrc = CartesianIndices((1:2:6, 1:7, 3:4))
                @test test_block(zeros(Float64, 6, 7, 8), Rdst, y, Rsrc)
            end
        end
    end

    @testset "cat" begin
        @test compare(hcat, AT, rand(Float32, 3), rand(Float32, 3))
        @test compare(hcat, AT, rand(Float32, ), rand(Float32, 1, 3))
        @test compare(hcat, AT, rand(Float32, 1, 3), rand(Float32))
        @test compare(hcat, AT, rand(Float32, 3), rand(Float32, 3, 3))
        @test compare(hcat, AT, rand(Float32, 3, 3), rand(Float32, 3))
        @test compare(hcat, AT, rand(Float32, 3, 3), rand(Float32, 3, 3))
        # like Base, a leading scalar is one row tall and spans the trailing dimensions
        @test compare_exact(hcat, AT, rand(Float32), rand(Float32, 1, 2, 3))
        @test compare_exact(hcat, AT, Int16(1), fill(Int32(2), 1, 0, 3, 2))
        @test_throws DimensionMismatch hcat(1f0, AT(rand(Float32, 3, 3)))
        @test_throws DimensionMismatch hcat(1f0, AT(rand(Float32, 2, 0)))
        #@test compare(hcat, AT, rand(Float32, 3, 3), rand(Float32))

        @test compare(vcat, AT, rand(Float32, 3), rand(Float32, 3))
        @test compare(vcat, AT, rand(Float32, 3, 3), rand(Float32, 3, 3))
        @test compare(vcat, AT, rand(Float32, ), rand(Float32, 3))
        @test compare(vcat, AT, rand(Float32, 3), rand(Float32))
        @test compare(vcat, AT, rand(Float32, ), rand(Float32, 3, 3))
        @test compare(vcat, AT, rand(Float32), rand(Float32, 1, 2, 3))
        #@test compare(vcat, AT, rand(Float32, 3, 3), rand(Float32))

        @test compare((a,b) -> cat(a, b; dims=4), AT, rand(Float32, 3, 4), rand(Float32, 3, 4))

        # block concatenation
        @test compare((a, b, c, d) -> [a b; c d], AT, rand(Float32, 2, 3), rand(Float32, 2, 1),
                      rand(Float32, 1, 3), rand(Float32, 1, 1))
        @test compare((a, b, c) -> [a b; c], AT, rand(Float32, 2, 2), rand(Float32, 2, 1),
                      rand(Float32, 1, 3))
        @test compare((a, b, c) -> [a b; c'], AT, rand(Float32, 2, 2), rand(Float32, 2, 1),
                      rand(Float32, 3))
        @test compare((a, b) -> [a;; b], AT, rand(Float32, 3), rand(Float32, 3))
        @test compare((a, b) -> [a;;; b], AT, rand(Float32, 2, 2), rand(Float32, 2, 2))
        @test compare((a, b, c, d, e, f, g, h) -> [a b; c d;;; e f; g h], AT,
                      (rand(Float32, 2, 2) for _ in 1:8)...)
        @test compare((a, b, c, d) -> [a; b;; c; d], AT, (rand(Float32, 2, 2) for _ in 1:4)...)
        @test compare_exact((a, b) -> [a;; b], AT, rand(Float32, 2), rand(Int32, 2))
        # rows whose blocks have different widths, so the column boundaries don't line up
        @test compare((a, b, c, d) -> [a b; c d;;; a b; c d], AT, rand(Float32, 2, 1),
                      rand(Float32, 2, 2), rand(Float32, 2, 2), rand(Float32, 2, 1))
        if Float64 in eltypes
            # promoting one row at a time would round 2^24 + 1 to Float32
            @test compare_exact((a, b, c) -> [a b; c], AT, [16_777_217], Float32[0],
                                zeros(1, 2))
            @test compare_exact((a, b, c, d) -> [a; b;; c; d], AT, [16_777_217], Float32[0],
                                [0.0], [0.0])
        end
        @test_throws DimensionMismatch [AT(rand(Float32, 2, 2)) AT(rand(Float32, 2, 2));
                                        AT(rand(Float32, 2, 3)) AT(rand(Float32, 3, 3))]
        # before Julia 1.12, Base throws a `BoundsError` for too few blocks and ignores extra ones
        if AT <: AbstractGPUArray
            @test_throws DimensionMismatch hvcat((2, 2), (AT(rand(Float32, 2, 2)) for _ in 1:3)...)
            @test_throws DimensionMismatch hvcat((2, 2), (AT(rand(Float32, 2, 2)) for _ in 1:5)...)
        end
    end

    @testset "reshape" begin
        @test compare(reshape, AT, rand(Float32, 10), Ref((10,)))
        @test compare(reshape, AT, rand(Float32, 10), Ref((10,1)))
        @test compare(reshape, AT, rand(Float32, 10), Ref((1,10)))
        @test compare(reshape, AT, [1 2 3 4; 5 6 7 8], Ref((1,8)))

        @test_throws Exception reshape(AT(rand(Float32, 10)), (10,2))
    end

    @testset "stack" begin
        # along every dimension, not only a new trailing one
        for sz in ((3,), (3, 4), (2, 3, 2)), dims in 1:length(sz)+1
            @test compare(x -> stack(_ -> x, 1:2; dims), AT, rand(Float32, sz...))
            @test compare((x, y) -> stack((x, y); dims), AT, rand(Float32, sz...), rand(Float32, sz...))
        end
        @test_throws DimensionMismatch stack((AT(rand(Float32, 3)), AT(rand(Float32, 4))); dims = 1)
    end

    AT <: AbstractGPUArray && @testset "ntuple test" begin
        result = AT(Vector{NTuple{3, Float32}}(undef, 1))
        ntuple_test(get_backend(result))(result, Val(3); ndrange = 1)
        @test Array(result)[1] == (77, 2*77, 3*77)
        x = 88f0
        ntuple_closure(get_backend(result))(result, Val(3), x; ndrange = 1)
        @test Array(result)[1] == (x, 2*x, 3*x)
    end

    AT <: AbstractGPUArray && @testset "cartesian iteration" begin
        Ac = rand(Float32, 32, 32)
        A = AT(Ac)
        result = fill!(copy(A), 0.0f0)
        cartesian_iter(get_backend(A))(result, A; ndrange = size(A))
        @test Array(result) == Ac
    end

    AT <: AbstractGPUArray && @testset "Custom kernel from Julia function" begin
        x = AT(rand(Float32, 100))
        y = AT(rand(Float32, 100))
        clmap!(get_backend(x))(-, x, y; ndrange = size(x))
        jy = Array(y)
        @test map!(-, jy, jy) ≈ Array(x)
    end

    @testset "map" begin
        @test compare((a, b)-> map(+, a, b),    AT, rand(Float32, 10), rand(Float32, 10))
        @test compare((a, b)-> map!(-, a, b),   AT, rand(Float32, 10), rand(Float32, 10))
        @test compare((a, b, c, d)-> map!(*, a, b, c, d), AT, rand(Float32, 10), rand(Float32, 10), rand(Float32, 10), rand(Float32, 10))
        if VERSION >= v"1.12"
            @test compare(a-> map!(sqrt, a), AT, rand(Float32, 10))
        else
            @test_throws ArgumentError map!(sqrt, AT(rand(Float32, 10)))
        end
    end

    @testset "repeat" begin
        @test compare(a-> repeat(a, 5, 6),  AT, rand(Float32, 10))
        @test compare(a-> repeat(a, 5),     AT, rand(Float32, 10))
        @test compare(a-> repeat(a, 5),     AT, rand(Float32, 5, 4))
        @test compare(a-> repeat(a, 4, 3),  AT, rand(Float32, 10, 15))
        @test compare(a-> repeat(a, 0),     AT, rand(Float32, 10))
        @test compare(a-> repeat(a, 0),     AT, rand(Float32, 5, 4))
        @test compare(a-> repeat(a, 4, 0),  AT, rand(Float32, 10, 15))

        # Test inputs.
        x = rand(Float32, 10)
        xmat = rand(Float32, 2, 10)
        xarr = rand(Float32, 3, 2, 10)

        # Note: When testing repeat(x; inner) need to hit both `repeat_inner_src_kernel!`
        # and `repeat_inner_dst_kernel!` to get full coverage.

        # Inner.
        @test compare(a -> repeat(a, inner=(2, )), AT, x)
        @test compare(a -> repeat(a, inner=(2, 3)), AT, xmat)
        @test compare(a -> repeat(a, inner=(3, 2)), AT, xmat)
        @test compare(a -> repeat(a, inner=(2, 3, 4)), AT, xarr)
        @test compare(a -> repeat(a, inner=(4, 3, 2)), AT, xarr)
        # Outer.
        @test compare(a -> repeat(a, outer=(2, )), AT, x)
        @test compare(a -> repeat(a, outer=(2, 3)), AT, xmat)
        @test compare(a -> repeat(a, outer=(2, 3, 4)), AT, xarr)
        # Both.
        @test compare(a -> repeat(a, inner=(2, ), outer=(2, )), AT, x)
        @test compare(a -> repeat(a, inner=(2, 3), outer=(2, 3)), AT, xmat)
        @test compare(a -> repeat(a, inner=(2, 3, 4), outer=(2, 1, 4)), AT, xarr)
        # Repeat which expands dimensionality.
        @test compare(a -> repeat(a, inner=(2, 1, 3)), AT, x)
        @test compare(a -> repeat(a, inner=(3, 1, 2)), AT, x)
        @test compare(a -> repeat(a, outer=(2, 1, 3)), AT, x)
        @test compare(a -> repeat(a, inner=(2, 1, 3), outer=(2, 2, 3)), AT, x)

        @test compare(a -> repeat(a, inner=(2, 1, 3)), AT, xmat)
        @test compare(a -> repeat(a, inner=(3, 1, 2)), AT, xmat)
        @test compare(a -> repeat(a, outer=(2, 1, 3)), AT, xmat)
        @test compare(a -> repeat(a, inner=(2, 1, 3), outer=(2, 2, 3)), AT, xmat)
    end

    @testset "circshift" begin
        @test compare(x->circshift(x, (0,1)), AT, reshape(Vector(1:16), (4,4)))
    end

    @testset "copy" begin
        a = AT([1])
        b = copy(a)
        fill!(b, 0)
        @test Array(b) == [0]
        @test Array(a) == [1]
    end

    @testset "input output" begin
        # compact=false to avoid type aliases
        replstr(x, kv::Pair...) = sprint((io,x) -> show(IOContext(io, :compact => false, :limit => true, :displaysize => (24, 80), kv...), MIME("text/plain"), x), x)
        showstr(x, kv::Pair...) = sprint((io,x) -> show(IOContext(io, :limit => true, :displaysize => (24, 80), kv...), x), x)

        @testset "showing" begin
            # vectors and non-vector arrays showing
            # are handled differently in base/arrayshow.jl
            A = AT(Int64[1])
            B = AT(Int64[1 2;3 4])

            msg = replstr(A)
            @test occursin(Regex("^1-element $AT{Int64,\\s?1.*}:\n 1\$"), msg)

            # # result of e.g. `print` differs on 32bit and 64bit machines
            # due to different definition of `Int` type
            # print([1]) shows as [1] on 64bit but Int64[1] on 32bit
            # GPU arrays show as a constructor call around their contents
            wrap(str) = AT <: AbstractGPUArray ? "$(nameof(AT))($str)" : str
            msg = showstr(A)
            @test msg == wrap("[1]") || msg == wrap("Int64[1]")

            msg = replstr(B)
            @test occursin(Regex("^2×2 $AT{Int64,\\s?2.*}:\n 1  2\n 3  4\$"), msg)

            msg = showstr(B)
            @test msg == wrap("[1 2; 3 4]") || msg == wrap("Int64[1 2; 3 4]")

            @test showstr(AT(Int64[])) == wrap("Int64[]")
            @test showstr(AT(fill(1))) == wrap("fill(1)")

            # wrapped arrays are named after their storage, with materialized contents
            msg = showstr(B')
            @test msg == wrap("[1 3; 2 4]") || msg == wrap("Int64[1 3; 2 4]")
            msg = showstr(view(B, 1, :))
            @test msg == wrap("[1, 2]") || msg == wrap("Int64[1, 2]")

            # the type is omitted when the context already implies it
            @test endswith(showstr([A, A]), "[[1], [1]]")
            @test endswith(showstr([B]), "[[1 2; 3 4]]")
            @test endswith(showstr([AT(Float32[1])]), "[[1.0]]")
            @test endswith(showstr(AbstractVector{Int64}[A]), "[$(wrap("[1]"))]")

            if AT <: AbstractGPUArray
                @test showstr(AT(zeros(Int64, 0, 2))') == wrap("Matrix{Int64}(undef, 2, 0)")
                # an abstract `:typeinfo` names no constructor
                @test endswith(showstr(AbstractGPUArray[A]), "[$(wrap("[1]"))]")
            end

            # wrappers with a printer of their own (LinearAlgebra's are new in 1.12) keep it
            if VERSION >= v"1.12"
                T = Tridiagonal(AT(Int64[3]), AT(Int64[1, 2]), AT(Int64[4]))
                @test showstr(T) == "Tridiagonal($(wrap("[3]")), $(wrap("[1, 2]")), $(wrap("[4]")))"
            end

            # the printing of Adjoint depends on global state
            msg = replstr(A')
            @test occursin(Regex("^1×1 Adjoint{Int64,\\s?$AT{Int64,\\s?1.*}}:\n 1\$"), msg) ||
                occursin(Regex("^1×1 LinearAlgebra.Adjoint{Int64,\\s?$AT{Int64,\\s?1.*}}:\n 1\$"), msg) ||
                occursin(Regex("^1×1 adjoint\\(::$AT{Int64,\\s?1.*}\\) with eltype Int64:\n 1\$"), msg)
        end
    end

    @testset "view" begin
      @test compare(AT, rand(Float32, 5)) do x
        y = x[2:4]
        y .= 1
        x
      end

      @test compare(AT, rand(Float32, 5)) do x
        y = view(x, 2:4)
        y .= 1
        x
      end

      @test compare(x->view(x, :, 1:4, 3), AT, rand(Float32, 5, 4, 3))
      @test compare(x->view(x, Base.Slice(Base.OneTo(5)), 1:4, 3), AT, rand(Float32, 5, 4, 3))

      let x = AT(rand(Float32, 4, 4))
        @test first(parentindices(@inferred(view(x, [1, 2], 1)))) isa AT
      end

      # a view of a non-contiguous view is a SubArray, so its indices need uploading too
      let x = AT(rand(Float32, 8, 8))
        v = view(view(x, diagind(x)), [1, 3, 4, 6])
        @test only(parentindices(v)) isa AT
      end

      @test compare(AT, rand(Float32, 8, 8), rand(Float32, 4)) do x, y
        d = view(x, diagind(x))
        view(d, [1, 3, 4, 6]) .= view(y, [1, 2, 3, 4])
        x
      end

      @test compare(AT, rand(Float32, 8, 8)) do x
        view(view(x, diagind(x)), [2, 5]) .= 1
        x
      end

      @test compare(AT, rand(Float32, 8, 8)) do x
        collect(view(view(x, diagind(x)), [1, 3, 5]))
      end

      # LinearAlgebra 1.12+ forwards views of a real adjoint to its parent, bypassing the
      # `view` method on the parent
      let x = AT(rand(Float32, 4, 4))
        @test any(i -> i isa AT, parentindices(view(adjoint(x), [1, 2], 1)))
      end

      # wrappers whose `parent` is themselves
      let x = Tridiagonal(AT(rand(Float32, 3)), AT(rand(Float32, 4)), AT(rand(Float32, 3)))
        @test view(x, 1:2, 1:2) isa SubArray
      end
      let x = Bidiagonal(AT(rand(Float32, 4)), AT(rand(Float32, 3)), :U)
        @test view(x, :) isa SubArray
      end

      let x = AT(rand(Float32, 5, 4, 3))
        @test_throws BoundsError view(x, :, :, 1:10)
      end

      @testset "selectdim" begin
        @test compare(x -> selectdim(x, 3, 1), AT, rand(Float32, 2, 2, 2))
        let x = AT(rand(Float32, 5, 4, 3))
          @test typeof(selectdim(x, 3, 1)) == typeof(view(x, :, :, 1))
          @test typeof(selectdim(x, 2, 1)) == typeof(view(x, :, 1, :))
        end
      end

      # bug in parentindices conversion
      let x = AT{Int}(undef, 1, 1)
        x[1,:] .= 42
        @test Array(x)[1,1] == 42
      end

      # bug in conversion of indices (#506)
      show(devnull, AT(view(ones(Float32, 1), [1])))

      # performance loss due to Array indices
      let x = AT{Int}(undef, 1)
        i = [1]
        y = view(x, i)
        @test parent(y) isa AT
        @test parentindices(y) isa Tuple{<:AT}
      end

      @testset "GPU array source" begin
          a = rand(Float32, 3)
          i = rand(1:3, 2)
          @test compare(view, AT, a, i)
          @test compare(view, AT, a, view(i, 2:2))
      end

      @testset "CPU array source" begin
          a = rand(Float32, 3)
          i = rand(1:3, 2)
          # (a `Ref` keeps the indices on the host)
          @test compare(view, AT, a, Ref(i))
          @test compare(view, AT, a, Ref(view(i, 2:2)))
      end

      # mixed AbstractUnitRange indices: contiguity must be determined at
      # runtime since the type `UnitRange` doesn't encode length (#2653).
      # GPU-only: the "contiguous view collapses to AT" behavior is provided by
      # GPUArrays' `unsafe_contiguous_view`; `Base.view` on a plain `Array`
      # always returns a `SubArray`.
      if AT <: AbstractGPUArray
        @testset "mixed range contiguity" begin
          A = AT(rand(Float32, 5, 4))
          B = AT(rand(Float32, 5, 4, 3))

          # contiguous cases: should collapse to the array type itself
          @test view(A, 1:1, 1:1) isa AT
          @test view(A, 1:2, 1:1) isa AT
          @test view(A, 1:5, 1:2) isa AT
          @test view(A, 1:5, 2:3) isa AT
          @test view(B, 1:1, 1:1, 1:1) isa AT
          @test view(B, 1:5, 1:4, 1:1) isa AT
          @test view(B, 1:5, 2:3, 1:1) isa AT
          @test view(B, 1:5, 2:3, 2:2) isa AT
          @test view(B, 1:5, 2:3, 2)   isa AT
          @test view(B, 1:5, 1:4, 2:3) isa AT

          # non-contiguous cases: must stay as SubArray
          @test view(A, 1:2, 1:2)      isa SubArray
          @test view(A, 1:1, 2:3)      isa SubArray
          @test view(B, 1:5, 1:1, 1:2) isa SubArray
          @test view(B, 1:5, 1:2, 1:2) isa SubArray
          @test view(B, 1:2, 1:2, 1:1) isa SubArray

          # values must match in all cases
          Acpu = Array(A); Bcpu = Array(B)
          for idx in [(1:1,1:1), (1:4,1:2), (1:5,2:3), (1:2,1:2), (1:1,2:3)]
              @test Array(view(A, idx...)) == view(Acpu, idx...)
          end
          for idx in [(1:5,2:3,1:1), (1:5,2:3,2), (1:5,1:4,2:3),
                      (1:5,1:1,1:2), (1:5,1:2,1:2), (1:2,1:2,1:1)]
              @test Array(view(B, idx...)) == view(Bcpu, idx...)
          end

          # reshape of a 1-element view (original report in #2653)
          let C = AT(rand(ComplexF32, 4, 5))
              v = @view C[1:1, 1:1]
              @test v isa AT
              @test reshape(v, (1, 1)) isa AT
          end
        end
      end
    end

    @testset "reinterpret" begin
      A = Int32[-1,-2,-3]
      dA = AT(A)
      dB = reinterpret(UInt32, dA)
      @test reinterpret(UInt32, A) == Array(dB)

      # to an element type of another size: a vector, a matrix, and reshaped afterwards
      for a in (rand(ComplexF32, 22), rand(ComplexF32, 4, 4))
        @test Array(reinterpret(Float32, AT(a))) == reinterpret(Float32, a)
      end
      let a = rand(ComplexF32, 100)
        @test Array(reshape(reinterpret(Float32, AT(a)), (20, 10))) ==
              reshape(reinterpret(Float32, a), (20, 10))
      end

      @test collect(reinterpret(Int32, AT(fill(1f0))))[] == reinterpret(Int32, 1f0)

      @testset "reinterpret of view with non-aligned offset" begin
        a = AT(Int32[1,2,3,4,5,6,7,8,9])
        v = view(a, 2:7)  # offset of 1 Int32 = 4 bytes
        r = reinterpret(Int64, v)  # Int64 = 8 bytes; 4 is not a multiple of 8
        @test Array(r) == reinterpret(Int64, @view Array(a)[2:7])
      end

      @testset "reinterpret(reshape)" begin
        a = AT(ComplexF32[1.0f0+2.0f0*im, 2.0f0im, 3.0f0im])
        b = reinterpret(reshape, Float32, a)
        @test a isa AT{ComplexF32, 1}
        if AT <: AbstractGPUArray
          # only GPUArrays materialize the reinterpret(reshape) wrapper
          @test b isa AT{Float32, 2}
        end
        @test(Array(b) == [1.0 0.0 0.0; 2.0 2.0 3.0],
              broken=(AT <: Array &&
                        (v"1.11.0-DEV.727" <= VERSION < v"1.11.0-beta2" || # broken in JuliaLang/julia#51760 & reverted in beta2
                          v"1.12.0-" <= VERSION < v"1.12.0-DEV.528"
                        )
                      )
              )

        a = AT(Float32[1.0 0.0 0.0; 2.0 2.0 3.0])
        b = reinterpret(reshape, ComplexF32, a)
        @test Array(b) == ComplexF32[1.0f0+2.0f0*im, 2.0f0im, 3.0f0im]
      end

      if AT <: AbstractGPUArray
        @test_throws "cannot reinterpret an `Union{Nothing, Int64}` array to `Float64`, because not all types are bitstypes" reinterpret(Float64, AT([1,nothing]))

        @test_throws "cannot reinterpret a zero-dimensional `Float32` array to `Int128` which is of a different size" reinterpret(Int128, AT(fill(1f0)))

        @test_throws "cannot reinterpret an `Float32` array to `Int128` whose first dimension has size `3`." reinterpret(Int128, AT(ones(Float32, 3)))
      end
    end
end
