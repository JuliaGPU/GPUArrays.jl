@testsuite "broadcasting" (AT, eltypes)->begin
    broadcasting(AT, eltypes)
end

@testsuite "broadcasting/map" (AT, eltypes)->begin
    map_tests(AT, eltypes)
end

@testsuite "broadcasting/misc" (AT, eltypes)->begin
    vec3(AT, eltypes)
    unknown_wrapper(AT, eltypes)
    composed_function(AT, eltypes)
    aliased_view(AT, eltypes)
    equal_axes(AT, eltypes)
end

test_idx(idx, A::AbstractArray{T}) where T = A[idx] * T(2)

function testv3_1(a, b)
    x = a .* b
    y =  x .+ b
    @inbounds return y[1]
end

function testv3_2(a, b)
    x = a .* b
    y =  x .+ b
    return y
end

# more complex function for broadcast
function test_kernel(a::T, b) where T
    c = a
    for i=1:5
        c += T(b)
        c = a * T(2)
    end
    return c
end

function broadcasting(AT, eltypes)
    for ET in representative_eltypes(eltypes)
        N = 10
        @testset "broadcast $ET" begin
            @testset "RefValue" begin
                cidx = rand(1:Int(N), 2*N)
                gidx = AT(cidx)
                cy = rand(ET, 2*N)
                gy = AT(cy)
                cres = fill(zero(ET), size(cidx))
                gres = AT(cres)
                gres .= test_idx.(gidx, Base.RefValue(gy))
                cres .= test_idx.(cidx, Base.RefValue(cy))
                @test Array(gres) == cres

                # a `Ref` of a type, as passed by `convert.(T, A)`
                @test compare(a -> convert.(ET, a), AT, rand(ET, N))
            end

            @testset "Tuple" begin
                @test compare(AT, rand(ET, 3, N), rand(ET, 3, N), rand(ET, N), rand(ET, N), rand(ET, N)) do out, arr, a, b, c
                    broadcast!(out, arr, (a, b, c)) do xx, yy
                        xx + first(yy)
                    end
                end
            end

            @testset "Number" begin
                A = AT(rand(ET, N))
                x = rand(ET)
                A .= x
                @test all(isequal(x), Array(A))
            end

            @testset "Adjoint and Transpose" begin
                A = AT(rand(ET, N))
                A' .= ET(2)
                @test all(isequal(ET(2)'), Array(A))
                transpose(A) .= ET(1)
                @test all(isequal(ET(1)), Array(A))
            end

            ############
            # issue #27
            @test compare((a, b)-> a .+ b, AT, rand(ET, 4, 5, 3), rand(ET, 1, 5, 3))
            @test compare((a, b)-> a .+ b, AT, rand(ET, 4, 5, 3), rand(ET, 1, 5, 1))

            ############
            # issue #22
            dim = (32, 32)
            @test compare(AT, rand(ET, dim), rand(ET, dim), rand(ET, dim)) do tmp, a1, a2
                tmp .=  a1 .+ a2 .* ET(2)
            end

            ############
            # issue #21
            if ET in (Float32, Float64)
                @test compare((a1, a2)-> muladd.(ET(2), a1, a2), AT, rand(ET, dim), rand(ET, dim))
                #########
                # issue #41
                # The first issue is likely https://github.com/JuliaLang/julia/issues/22255
                # since GPUArrays adds some arguments to the function, it becomes longer longer, hitting the 12
                # so this wont fix for now
                @test compare(AT, rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim)) do a1, a2, a3, a4, a5, a6
                    c1, c2, c3, c4, c5 = ET(1.2), ET(1.3), ET(1.4), ET(1.5), ET(1.6)
                    @. a1 = a2 + c1 * (c2 * a3 + c3 * a4 + c4 * a5 + c5 * a6)
                end

                @test compare(AT, rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim)) do u, uprev, duprev, ku
                    fract = ET(1//2)
                    dt = ET(1.4)
                    dt2 = dt^2
                    @. u = uprev + dt*duprev + dt2*(fract*ku)
                end
                @test compare((x) -> (-).(x), AT, rand(ET, 2, 3))

                @test compare(AT, rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim), rand(ET, dim)) do utilde, gA, k1, k2, k3, k4
                    btilde1 = ET(1)
                    btilde2 = ET(1)
                    btilde3 = ET(1)
                    btilde4 = ET(1)
                    dt = ET(1)
                    @. utilde = dt*(btilde1*k1 + btilde2*k2 + btilde3*k3 + btilde4*k4)
                end

                @testset "0D" begin
                    x = AT{ET}(undef)
                    x .= ET(1)
                    @test collect(x)[] == ET(1)
                    x /= ET(2)
                    @test collect(x)[] == ET(0.5)
                end
            end

            @test compare((x) -> fill!(x, 1), AT, rand(ET, 3,3))
            @test compare((x, y) -> map(+, x, y), AT, rand(ET, 2, 3), rand(ET, 2, 3))

            @test compare((x) -> 2x, AT, rand(ET, 2, 3))
            @test compare((x, y) -> x .+ y, AT, rand(ET, 2, 3), rand(ET, 1, 3))
            @test compare((z, x, y) -> z .= x .+ y, AT, rand(ET, 2, 3), rand(ET, 2, 3), rand(ET, 2))

            @test compare(A -> A .= identity.(ET(10)), AT, rand(ET, 40, 40))
            @test compare(A -> test_kernel.(A, ET(10)), AT, rand(ET, 40, 40))
            @test compare(A -> A .* ET(10), AT, rand(ET, 40, 40))
            @test compare((A, B) -> A .* B, AT, rand(ET, 40, 40), rand(ET, 40, 40))
            @test compare((A, B) -> A .* B .+ ET(10), AT, rand(ET, 40, 40), rand(ET, 40, 40))

            # broadcasting a type, which isn't a valid kernel argument by itself
            @test compare(A -> ET.(A), AT, rand(ET, 2, 3))

            # `+` and `-` require matching shapes and do not broadcast, even when back-ends
            # implement them with a library call (e.g., CUBLAS geam; see CUDA.jl#2812)
            @testset "mismatched sizes" begin
                a = AT(rand(ET, 10, 1))
                b = AT(rand(ET, 3, 1))
                c = AT(rand(ET, 10, 3))
                @test_throws DimensionMismatch a + b
                @test_throws DimensionMismatch b + a
                @test_throws DimensionMismatch a - b
                @test_throws DimensionMismatch a + c
                @test_throws DimensionMismatch c - a
                @test_throws DimensionMismatch a .+ b
                @test compare((x, y) -> x .+ y, AT, rand(ET, 10, 1), rand(ET, 10, 3))
            end
        end
    end

    @testset "stackoverflow in copy(::Broadcast)" begin
        copy(Base.broadcasted(identity, AT(Int[])))
    end
end

function map_tests(AT, eltypes)
    for ET in eltypes
        @testset "map! $ET" begin
            @test compare(AT, rand(ET, 2,2), rand(ET, 2,2)) do x,y
                map!(+, x, y)
            end
            @test compare(AT, rand(ET, 2), rand(ET, 2,2)) do x,y
                map!(+, x, y)
            end
            @test compare(AT, rand(ET, 2,2), rand(ET, 2)) do x,y
                map!(+, x, y)
            end
            @test compare(AT, rand(ET, 2), 1:2) do x, y
                map!(+, x, y)
            end
            @test compare(AT, rand(ET, 0), rand(ET, 0)) do x, y
                map!(+, x, y)
            end
            # elements are paired in memory order, up to the shortest container
            @test compare(AT, rand(ET, 4), rand(ET, 2, 2), 1:4) do x, y, z
                map!(+, x, y, z)
            end
            @test compare(AT, rand(ET, 2, 2), rand(ET, 4), rand(ET, 3, 2)) do x, y, z
                map!(+, x, y, z)
            end
            @test compare(AT, rand(ET, 3), rand(ET, 4), rand(ET, 2, 2)) do x, y, z
                map!(+, x, y, z)
            end
            # linear indices that do not start at 1
            @test compare(AT, rand(ET, 4), Base.IdentityUnitRange(0:3)) do x, y
                map!(+, x, x, y)
            end
            # overlapping source and destination, large enough for a race to show
            # (Base's `map!` does not unalias, so this only holds for GPU arrays)
            if AT <: AbstractGPUArray
                x = AT(rand(ET, 2^20))
                y = Array(x)
                map!(identity, view(x, :), view(x, reverse(axes(x, 1))))
                @test Array(x) == reverse(y)
            end
        end

        @testset "map $ET" begin
            @test compare(AT, rand(ET, 2,2), rand(ET, 2,2)) do x,y
                map(+, x, y)
            end
            @test compare(AT, rand(ET, 2), rand(ET, 2,2)) do x,y
                map(+, x, y)
            end
            @test compare(AT, rand(ET, 2,2), rand(ET, 2)) do x,y
                map(+, x, y)
            end
            @test compare(AT, rand(ET, 0), rand(ET, 2)) do x, y
                map(+, x, y)
            end
            # issue #580
            @test compare(AT, rand(ET, 2), 1:2) do x, y
                map(+, x, y)
            end
            # issue #882: inputs of different shapes are paired in memory order, as by `zip`
            @test compare(AT, rand(ET, 1, 4), rand(ET, 4)) do x, y
                map(+, x, y)
            end
            @test compare(AT, rand(ET, 2, 2), 1:4) do x, y
                map(+, x, y)
            end
            @test compare(AT, rand(ET, 2, 2), rand(ET, 2, 1), rand(ET, 3)) do x, y, z
                map(+, x, y, z)
            end
            # ... but like Base, inputs of the same dimensionality must have the same size
            @test_throws DimensionMismatch map(+, AT(rand(ET, 2, 2)), AT(rand(ET, 2, 1)))
            ############
            # issue #598
            @test compare(AT, rand(ET, ()), rand(ET, ())) do x, y
                map(+, x, y)
            end
            # like Base, mapping over adjoint vectors preserves the wrapper
            let x = AT(rand(ET, 3))
                @test map(+, x', x') isa Adjoint
                @test Array(map(+, x', x')) == Array(x' .+ x')
            end
            # unsupported element types are reported before compiling a kernel
            if AT <: AbstractGPUArray
                @test_throws ArgumentError map((x, y) -> string(x), AT(rand(ET, 2)), AT(rand(ET, 2)))
                @test_throws ArgumentError map((x, y) -> string(x), AT(rand(ET, 2)), AT(rand(ET, 3)))
            end
        end
    end

    @testset "map with types and compositions" begin
        x, y, z = rand(Float32, 3), rand(Float32, 3), rand(Float32, 4)
        if ComplexF32 in eltypes
            for f in (ComplexF32, Complex, conj ∘ ComplexF32, abs ∘ Complex)
                @test compare((d, x, y) -> map!(f, d, x, y), AT, zeros(ComplexF32, 3), x, y)
                @test compare((x, y) -> map(f, x, y), AT, x, y)
                @test compare((x, y) -> map(f, x, y), AT, x, z)
            end
        end
    end
end

function vec3(AT, eltypes)
    @testset "vec 3" begin
        N = 20

        xc = map(x-> ntuple(i-> rand(Float32), Val(3)), 1:N)
        yc = map(x-> ntuple(i-> rand(Float32), Val(3)), 1:N)

        x = AT(xc)
        y = AT(yc)

        res1c = fill(0f0, N)
        res2c = similar(xc)

        res1 = AT(res1c)
        res2 = AT(res2c)

        res1 .= testv3_1.(x, y)
        res1c .= testv3_1.(xc, yc)
        @test Array(res1) ≈ res1c

        res2 .= testv3_2.(x, y)
        res2c .= testv3_2.(xc, yc)
        @test all(map((a, b)-> all(a .≈ b), Array(res2), res2c))
    end
end

# A help struct to test style-based broadcast dispatch with unknown array wrapper.
# `WrapArray(A)` behaves like `A` during broadcast. But its not a `BroadcastGPUArray`.
struct WrapArray{T,N,P<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::P
end
Base.@propagate_inbounds Base.getindex(A::WrapArray, i::Integer...) = A.data[i...]
Base.@propagate_inbounds Base.setindex!(A::WrapArray, v::Any, i::Integer...) = setindex!(A.data, v, i...)
Base.size(A::WrapArray) = size(A.data)
# For kernal support
Adapt.adapt_structure(to, s::WrapArray) = WrapArray(Adapt.adapt(to, s.data))
# For broadcast support
Broadcast.BroadcastStyle(::Type{WrapArray{T,N,P}}) where {T,N,P} = Broadcast.BroadcastStyle(P)
KernelAbstractions.get_backend(a::WA) where WA <: WrapArray = get_backend(a.data)


function unknown_wrapper(AT, eltypes)
    for ET in representative_eltypes(eltypes)
        @views @testset "unknown wrapper $ET" begin
            A = AT(rand(ET, 10, 10))
            WA = WrapArray(A)
            # test for dispatch with src's BroadcastStyle.
            @test Array(WA .+ ET(1)) == Array(A .+ ET(1))
            @test Array(WA .+ WA) == Array(WA .+ A) == Array(A .+ A)
            @test Array(WA .+ A[:,1]) == Array(A .+ A[:,1])
            @test Array(WA .+ A[1,:]) == Array(A .+ A[1,:])
            # test for dispatch with dest's BroadcastStyle.
            WA .= ET(1)
            @test all(isequal(ET(1)), Array(A))
        end
    end
end

# issue #716: a strided view shares the parent's allocation, but the view's
# parent is a reshape. In-place broadcast has to copy that view before writing.
function aliased_view(AT, eltypes)
    # Metal and some oneAPI devices reject Float64; pick a type the backend listed.
    ET = Float32 in eltypes ? Float32 : first(eltypes)
    @testset "aliased view" begin
        A = AT(-ones(ET, 3, 3))
        v = view(A, 1:4:9)
        @test Base.mightalias(A, v)
        @test Base.mightalias(A, reshape(A, :))
        @test !Base.mightalias(A, AT(-ones(ET, 3, 3)))

        @test compare(AT, -ones(ET, 3, 3)) do B
            B .*= sign.(view(B, 1:4:9))
            B
        end
    end
end

function composed_function(AT, eltypes)
    sq(x) = x*x
    for ET in representative_eltypes(eltypes)
        @testset "ComposedFunction $ET" begin
            a = AT(rand(ET, 8))
            b = AT(rand(ET, 8))
            ca, cb = Array(a), Array(b)

            @test Array(broadcast(sq ∘ (+), a, b))   ≈ (ca .+ cb).^2
            @test Array((sq ∘ (+)).(a, b))           ≈ (ca .+ cb).^2
            @test Array((sq ∘ sq ∘ (+)).(a, b))      ≈ ((ca .+ cb).^2).^2
            @test Array((sq ∘ identity).(a))         ≈ ca.^2
            @test Array((sq ∘ (+)).(a, Ref(ET(2))))  ≈ (ca .+ ET(2)).^2
            @test Array((identity ∘ (-)).(a, b))     ≈ ca .- cb
        end
    end
end

# dense arrays with the axes of the destination are indexed linearly, all others aren't
function equal_axes(AT, eltypes)
    ET = Float32 in eltypes ? Float32 : first(eltypes)
    @testset "equal axes $(length(dims))D" for dims in ((4, 3), (4, 3, 2), (2, 3, 2, 2))
        A, B = rand(ET, dims), rand(ET, dims)
        @test compare((a, b) -> a .* b .+ a, AT, A, B)
        @test compare((a, b) -> a .+ fill!(similar(a, ()), one(ET)) .* b, AT, A, B)
        @test compare((a, b) -> a .+ Ref(ET(2)) .* b, AT, A, B)
        # expansion of a singleton or missing dimension, also in a nested broadcast
        @test compare((a, b) -> a .+ b, AT, A, rand(ET, 1, Base.tail(dims)...))
        @test compare((a, b) -> a .+ (b .* a), AT, A, rand(ET, dims[1]))
        # other arrays
        @test compare((a, b) -> a .+ view(b, dims[1]:-1:1, ntuple(_ -> :, length(dims) - 1)...),
                      AT, A, B)
        @test compare(a -> a .+ (1:dims[1]), AT, A)
    end

    @testset "equal axes, aliased" begin
        # updated in place
        A, B = rand(ET, 4, 4), rand(ET, 4, 4)
        @test compare((a, b) -> (a .= a .* b .+ a), AT, A, B)
        @test compare(a -> (a .= a .+ a'), AT, A)
        # overlapping, but not the same array
        X = rand(ET, 17)
        @test compare(AT, X) do x
            src = reshape(view(x, 1:16), 4, 4)
            dst = reshape(view(x, 2:17), 4, 4)
            dst .= src .+ src
            x
        end
    end
end
