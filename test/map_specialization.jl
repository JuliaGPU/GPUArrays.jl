# `map!` passes its function on into the launch chain. Julia doesn't specialize on a function
# argument that is only passed on, so GPUArrays' `map!` asks for it: its callers then invoke a
# method instance compiled for their function (e.g. for programs that `juliac --trim` builds).
using Test, JLArrays
import GPUArrays

add_one(v) = v + 1f0
map_add_one!(dest, src) = @noinline map!(add_one, dest, src)

@testset "map! specializes on its function" begin
    dest, src = JLArray(zeros(Float32, 4)), JLArray(Float32[1, 2, 3, 4])
    map_add_one!(dest, src)
    @test Array(dest) == Float32[2, 3, 4, 5]

    method = which(map!, Tuple{typeof(add_one), typeof(dest), typeof(src)})
    @test parentmodule(method) === GPUArrays

    code = only(code_typed(map_add_one!, Tuple{typeof(dest), typeof(src)}))[1]
    invoked = Core.MethodInstance[]
    for stmt in code.code
        Meta.isexpr(stmt, :invoke) || continue
        mi = stmt.args[1]
        isdefined(Core, :CodeInstance) && mi isa Core.CodeInstance && (mi = mi.def)
        mi isa Core.MethodInstance && mi.def === method && push!(invoked, mi)
    end
    @test length(invoked) == 1
    @test isconcretetype(only(invoked).specTypes.parameters[2])
end
