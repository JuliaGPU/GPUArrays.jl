# sparse arrays with JLArray storage: GPUArrays implements the formats, JLArrays only names
# them and adds constructors

const JLSparseVector{Tv,Ti} = GPUSparseVector{Tv,Ti,<:JLVector{Ti},<:JLVector{Tv}}
const JLSparseMatrixCSR{Tv,Ti} = GPUSparseMatrixCSR{Tv,Ti,<:JLVector{Ti},<:JLVector{Ti},<:JLVector{Tv}}
const JLSparseMatrixCSC{Tv,Ti} = GPUSparseMatrixCSC{Tv,Ti,<:JLVector{Ti},<:JLVector{Ti},<:JLVector{Tv}}
const JLSparseMatrixCOO{Tv,Ti} = GPUSparseMatrixCOO{Tv,Ti,<:JLVector{Ti},<:JLVector{Tv}}
const JLSparseMatrix = Union{JLSparseMatrixCSR,JLSparseMatrixCSC,JLSparseMatrixCOO}

# move the input to JLArray storage (keeping its format), then convert on the device
for (alias, S) in ((:JLSparseVector, :GPUSparseVector), (:JLSparseMatrixCSR, :GPUSparseMatrixCSR),
                   (:JLSparseMatrixCSC, :GPUSparseMatrixCSC), (:JLSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(A::AbstractArray) = $S(adapt(JLArray, A))
        $alias{Tv}(A::AbstractArray) where {Tv} = $S{Tv}(adapt(JLArray, A))
        $alias{Tv,Ti}(A::AbstractArray) where {Tv,Ti} = $S{Tv,Ti}(adapt(JLArray, A))
    end
end

# from buffers, which the result borrows
for (alias, S) in ((:JLSparseMatrixCSR, :GPUSparseMatrixCSR), (:JLSparseMatrixCSC, :GPUSparseMatrixCSC),
                   (:JLSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(p::JLVector{Ti}, i::JLVector{Ti}, v::JLVector, dims::NTuple{2,Integer}) where {Ti} =
            $S(p, i, v, dims)
        $alias{Tv,Ti}(p::JLVector{Ti}, i::JLVector{Ti}, v::JLVector{Tv}, dims::NTuple{2,Integer}) where {Tv,Ti} =
            $S(p, i, v, dims)
    end
end
JLSparseVector(i::JLVector, v::JLVector, len::Integer) = GPUSparseVector(i, v, len)
JLSparseVector{Tv,Ti}(i::JLVector{Ti}, v::JLVector{Tv}, len::Integer) where {Tv,Ti} =
    GPUSparseVector(i, v, len)

# densify on the device
JLArray{T,1}(x::JLSparseVector) where {T} = copyto!(similar(nonzeros(x), T, size(x)), x)
JLArray{T,2}(A::JLSparseMatrix) where {T} = copyto!(similar(nonzeros(A), T, size(A)), A)
