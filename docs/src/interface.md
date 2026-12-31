# Interface

To extend the above functionality to a new array type, you should use the types and
implement the interfaces listed on this page. GPUArrays is designed around having two
different array types to represent a GPU array: one that exists only on the host, and
one that actually can be instantiated on the device (i.e. in kernels).
Device functionality is then handled by [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

## Host abstractions

You should provide an array type that builds on the `AbstractGPUArray` supertype, such as:

```julia
mutable struct CustomArray{T, N} <: AbstractGPUArray{T, N}
    data::DataRef{Vector{UInt8}}
    offset::Int
    dims::Dims{N}
    ...
end

```

This will allow your defined type (in this case `JLArray`) to use the GPUArrays interface where available.
To be able to actually use the functionality that is defined for `AbstractGPUArray`s, you need to define a [KernelInterface](https://github.com/JuliaGPU/KernelAbstractions.jl/tree/main/lib/KernelInterface) back-end, which compiles and launches kernels, like so:

```julia
import KernelInterface as KI
struct CustomBackend <: KI.Backend end
KI.get_backend(a::CA) where CA <: CustomArray = CustomBackend()
```

There are numerous examples of potential interfaces for GPUArrays, such as with [JLArrays](https://github.com/JuliaGPU/GPUArrays.jl/blob/main/lib/JLArrays/src/JLArrays.jl), [CuArrays](https://github.com/JuliaGPU/CUDA.jl/blob/main/CUDACore/src/array.jl), and [ROCArrays](https://github.com/JuliaGPU/AMDGPU.jl/blob/main/src/array.jl).

## Alias detection

Without the hook below, all views of one buffer are treated as aliasing each other, so Base
and GPUArrays copy one of them before operations that write to the other (e.g. `copyto!`,
broadcasting, `accumulate!`). Report where an array's elements are stored to make that check
precise:

```@docs
GPUArrays.memory_location
```

## Vendor BLAS

GPUArrays implements LinearAlgebra's matrix products, triangular products and solves,
`Diagonal` products, matrix additions with transposed operands, and BLAS 1 functions such as
`dot`, `norm`, `axpy!` and `rotate!` for all GPU arrays. It checks dimensions, turns
transposed, symmetric and triangular wrappers into BLAS characters, handles `false` as a
strong zero, and then calls one of the hooks below. Their default methods use GPUArrays'
kernels; a back-end with a vendor BLAS library adds methods for the operand types and
eltypes that library supports, and everything else keeps using the defaults:

```julia
GPUArrays.blas_gemm!(tA, tB, α::Union{Bool,T}, A::StridedCuVecOrMat{T}, B::StridedCuVecOrMat{T},
                     β::Union{Bool,T}, C::StridedCuVecOrMat{T}) where {T<:CublasFloat} =
    CUBLAS.gemm!(tA, tB, α, A, B, β, C)
```

The hooks are only called with operands that a BLAS library can address:

- Operands are GPU arrays or strided views of them. Matrix operands have a unit row stride
  and a column stride of at least their number of rows; vectors have a positive stride.
- The operands of BLAS 1 hooks (`blas_scal!` to `blas_rot!`) are vectors with a positive
  stride or contiguous arrays, i.e. `length(x)` elements `stride(x, 1)` apart.
- Dimensions match, and no operand is empty.
- Operands have the same eltype, except for `blas_gemm!` and `blas_gemv!`.
- Scalars are `Bool`s or of the eltype of the output, to which they are promoted like
  LinearAlgebra does unless they are of a wider type. The exceptions: `blas_gemm!` can also
  receive other scalars, `blas_herk!` receives real ones, and BLAS 1 hooks and `blas_geam!`
  can receive real scalars for complex operands.
- Outputs don't share memory with inputs, except where a hook documents otherwise.

The BLAS 1, 2 and 3 hooks mirror the functions in `LinearAlgebra.BLAS`, and the extensions
the ones in cuBLAS:

```@docs
GPUArrays.blas_gemm!
GPUArrays.blas_symm!
GPUArrays.blas_syrk!
GPUArrays.blas_trmm!
GPUArrays.blas_trsm!
GPUArrays.blas_gemv!
GPUArrays.blas_symv!
GPUArrays.blas_trmv!
GPUArrays.blas_scal!
GPUArrays.blas_dot
GPUArrays.blas_nrm2
GPUArrays.blas_asum
GPUArrays.blas_axpy!
GPUArrays.blas_rot!
GPUArrays.blas_geam!
GPUArrays.blas_dgmm!
```

## Sparse arrays

GPUArrays implements sparse arrays for every back-end. There are four formats, which are
subtypes of `AbstractGPUSparseArray{Tv,Ti,N}` and so of SparseArrays' `AbstractSparseArray`:

| type | layout | fields |
|:--|:--|:--|
| `GPUSparseVector{Tv,Ti,Vi,Vv}` | like `SparseVector` | `nzInd`, `nzVal`, `len` |
| `GPUSparseMatrixCSC{Tv,Ti,Vp,Vi,Vv}` | compressed sparse columns, like `SparseMatrixCSC` | `colPtr`, `rowVal`, `nzVal`, `dims` |
| `GPUSparseMatrixCSR{Tv,Ti,Vp,Vi,Vv}` | compressed sparse rows | `rowPtr`, `colVal`, `nzVal`, `dims` |
| `GPUSparseMatrixCOO{Tv,Ti,Vi,Vv}` | coordinates, sorted in row-major order | `rowInd`, `colInd`, `nzVal`, `dims` |

`Tv` is the element type and `Ti` the index type. `Vp`, `Vi` and `Vv` are the types of the
dense vectors that store the pointers, indices and values, typically the back-end's GPU vectors
(`MtlVector{Int32,Metal.PrivateStorage}`, `CuVector{Float32}`, ...). They are part of the
type so that generic code can allocate results with `similar` on the buffers it already
has, and so that methods can dispatch on the storage. The matrices have another type parameter
and field, for the [cache](#Reusing-vendor-state). These are private, and can change in a minor
release. A matrix is constructed from its buffers, with the dimensions last:

```julia
A = GPUSparseMatrixCSR(rowPtr, colVal, nzVal, (m, n))
```

The pointers of a CSR or CSC matrix can be of another type than its indices. With `Int64`
pointers and `Int32` indices, a matrix can have more entries than an `Int32` can count without
storing 64-bit indices. Only the constructor above creates such a matrix from scratch: the
other ones and `sparse` use `Ti` for both. Its copies, and results of operations with it, have
pointers of that type too, or of the promoted type of the operands' pointers. Converting it with
`GPUSparseMatrixCSR{Tv,Ti}(A)` or `similar(A, Tv, Ti)` makes the pointers of type `Ti` again,
which throws an error if the number of entries does not fit. A `SparseMatrixCSC` uses one type
for both, so converting to it gives the promoted one.

The constructors only check what is known on the host (buffer lengths, whether the dimensions
fit the index type, and whether the number of stored entries fits the type of the pointers, or
of the indices for the formats without any). Like SparseArrays, the
formats are *canonical*: the indices within a row (CSR), column (CSC) or vector are sorted
and unique, and COO entries are sorted by row and then column without duplicates.
Explicitly stored zeros are allowed. Operations rely on these invariants and preserve them;
`GPUArrays.check_structure(A)` verifies them on the device.

Use `sparse(I, J, V, m, n)` to assemble a matrix from coordinates in any order. As existing code
constructs COO matrices from such coordinates directly, some operations sort the entries if
needed, and combine repeated ones: conversions to another format or to a dense array,
out-of-place broadcasts, sparse × sparse products and slices that return a vector. Other
operations, such as products with dense arrays, give wrong results.

The structs are immutable, and the same struct is used inside kernels: `adapt` converts
each buffer, so a kernel that receives a `GPUSparseMatrixCSR` can read `A.rowPtr`,
`A.colVal` and `A.nzVal` directly, and index it with `A[i, j]`.

The constructors above borrow their buffers, like SparseArrays' raw constructors; the
constructors that take another array, conversions and `copy` allocate new ones. It matters
which arrays share a buffer when one of them changes:

- Changing the values of an array (through `nonzeros(A)`, `rmul!`, or a broadcast like
  `A .*= 2`) is visible in every array that shares `nonzeros(A)`, and works with views.
- Changing its structure (`copyto!` between sparse arrays, `dropzeros!`, `fkeep!`, other
  in-place broadcasts, `mul!` into a sparse matrix) overwrites and resizes the buffers. The
  array must be the only user of all of its buffers: another array that shares some of them
  becomes invalid, as for a `SparseMatrixCSC`, and this is not detected. If the number of
  entries changes, buffers that cannot be resized, such as views, throw an error.
- After writing to the index buffers of a matrix directly, call
  `GPUArrays.reset_sparse_cache!(A)`.

### What a back-end needs to support sparse arrays

A back-end that supports dense arrays doesn't need any code for sparse ones. The formats store
their data in the back-end's vector type, which needs `similar`, `resize!`, `copyto!` from and
to the host, and a KernelAbstractions back-end, and use GPUArrays' `sortperm`, `accumulate!` and
`findall`. If a back-end has its own `sortperm`, that has to be stable by default.

Most back-ends will want to add some of the following:

1. Aliases for arrays with the back-end's storage, to give them a name and to dispatch on, and
   constructors for them:

   ```julia
   const MtlSparseMatrixCSR{Tv,Ti} =
       GPUSparseMatrixCSR{Tv,Ti,<:MtlVector{Ti},<:MtlVector{Ti},<:MtlVector{Tv}}
   MtlSparseMatrixCSR(A::AbstractArray) = GPUSparseMatrixCSR(adapt(MtlArray, A))
   ```

   This alias requires pointers of type `Ti`. A matrix with other pointers does not match it, so
   it uses the portable implementation instead of the methods for a vendor library, which would
   misread it.

   Constructors must be defined on the alias itself (including the `{Tv}` and `{Tv,Ti}`
   forms): methods of the generic type do not apply to a constrained alias.
2. Methods of `adapt_structure` for functions like `mtl` and `cu`, which also choose the types
   of the result, with one method per host format. Metal.jl's, for example, create CSR matrices
   with `Int32` indices, and convert `Float64` values to `Float32` like `mtl` does for dense
   arrays. Without these methods, a host sparse array is treated like any other array.
3. A constructor to convert to a dense array on the device, e.g.
   `MtlArray{T,2}(A::MtlSparseMatrixCSR) = copyto!(similar(nonzeros(A), T, size(A)), A)`.
   The generic constructor goes through the host.
4. Methods for the hooks below, to call vendor libraries.
5. Formats that GPUArrays doesn't implement, such as block-sparse matrices. These are structs of
   the back-end that subtype `AbstractGPUSparseArray`, with constructors to convert from and to
   the formats above. `mul!`, `*` with dense arrays, and triangular solves accept every
   `AbstractGPUSparseMatrix`, so they only need methods for the hooks. `sparse_gemm` is only
   called for the formats of GPUArrays, so products of two sparse matrices need methods of `*`.

### Vendor library hooks

As for [dense arrays](#Vendor-BLAS), GPUArrays implements LinearAlgebra's products and
triangular solves, and calls a hook to do the work. A back-end adds methods for the operands
its vendor library supports, and everything else keeps using the portable implementation:

| operation | hook | portable implementation |
|:--|:--|:--|
| sparse × dense vector | `sparse_mv!(tA, α, A, x, β, y)` | `generic_spmv!(y, tA, A, x, α, β)` |
| sparse × dense, dense × sparse | `sparse_mm!(tA, tB, α, A, B, β, C)` | `generic_spmm!(C, tA, tB, A, B, α, β)` |
| sparse × sparse | `sparse_gemm(A, B)` | `generic_spgemm(A, B)` |
| triangular solves | `sparse_sv!`, `sparse_sm!` | none |
| CSR ↔ CSC | `GPUSparseMatrixCSC(A)`, `GPUSparseMatrixCSR(A)` | `generic_regroup(A)` |
| CSR ↔ COO | `GPUSparseMatrixCOO(A)`, `GPUSparseMatrixCSR(A)` | `generic_expand(A)`, `generic_compress(A)` |

```julia
function GPUArrays.sparse_mv!(tA, α::Union{Bool,T}, A::CuSparseMatrixCSR{T}, x::DenseCuVector{T},
                              β::Union{Bool,T}, y::DenseCuVector{T}) where {T<:BlasFloat}
    # not supported by the vendor library
    tA in ('N', 'T', 'C') || return GPUArrays.generic_spmv!(y, tA, A, x, α, β)
    mv!(tA, α, A, x, β, y)
end
```

The product and solve hooks are called with checked operands:

- Dimensions match. No operand or result is empty, sparse operands have stored entries, and
  `α` is not zero. GPUArrays handles the other cases itself.
- Scalars are `Bool`s or of the eltype of the output, unless they are of a wider type. The
  output is write-only if `β` is zero.
- `tA` and `tB` are 'N', 'T' or 'C'. For the sparse operand of a product with a dense array
  they can also be 'S'/'s' or 'H'/'h', for the upper or lower triangle of a symmetric or
  Hermitian matrix, as some libraries support those directly.
- Dense operands are GPU arrays or wrappers like strided views, and eltypes and index types
  can differ. The signature of a method selects the storage and types it supports. `X` and `Y`
  in triangular solves are always plain arrays.
- Outputs don't share memory with inputs, except in triangular solves.
- The matrix of a triangular solve can lack some of its diagonal entries. What happens then
  depends on the library. Without any stored entries, GPUArrays returns the right-hand side for a
  unit diagonal, and throws a `SingularException` otherwise.

The portable implementations never call the hook they implement. Their results can differ in
rounding between versions, between back-ends, and from one run to the next. For CSC matrices,
and for transposed CSR and COO ones, `generic_spmv!` and `generic_spmm!` with the sparse matrix
on the left first convert it, which sorts its entries on every call; use CSR for repeated
`A * x`, and CSC for `A' * x`.

### Reusing vendor state

Some libraries analyze the sparsity pattern of a matrix before the first product with it, or
represent it by a handle. A back-end can keep these in the matrix, so that iterative algorithms
only pay for them once: `GPUArrays.sparse_cache(::Type{<:MyVector})` returns a new, mutable
object for every matrix, which the hooks get with `GPUArrays.sparse_cache(A)`, and
`GPUArrays.reset_sparse_cache!(::MyCache)` discards its contents. GPUArrays resets the cache
before it changes the structure of a matrix or frees it.

Changes of the values are not detected, so a cache can only hold what follows from the pattern.
The buffers that it keeps must be allocated in `GPUArrays.@uncached`. The first use of a matrix
may be in a user's `GPUArrays.@cached` block, which recycles the memory that is allocated there.

### Allocation and conversion

Generic code doesn't know the types of the back-end, so it allocates arrays like the buffers it
already has:

| need | idiom |
|:--|:--|
| a dense array on the same device and storage | `similar(nonzeros(A), T, dims)` |
| a new index or value buffer | `similar(A.colVal, Ti, n)`, `similar(A.nzVal, Tv, n)` |
| an empty matrix of the same format | `similar(A, Tv, (m, n))` |

`similar` follows SparseArrays: `similar(A)`, `similar(A, Tv)` and `similar(A, Tv, Ti)`
copy the structure and leave the values uninitialized, `similar(A, Tv, dims)` returns an
array without stored entries (a matrix of the same format for two dimensions, a vector for
one, a dense array for more), and `zero(A)` is an empty array of the same format.

Conversions:

- between formats (on the device), with the target format's constructor: `GPUSparseMatrixCSC(A)`, and
  `GPUSparseMatrixCSC{Tv,Ti}(A)` to also change the element and index types;
  `convert(GPUSparseMatrixCSC, A)` returns `A` itself if it already has that format;
- to the host, with `SparseMatrixCSC(A)`, `SparseVector(x)` or `Array(A)`;
- into an existing array, replacing its structure, with `copyto!`: between arrays of the same
  format, between a CSC matrix or a vector and its host counterpart in either direction, and
  from any of these formats to a `SparseMatrixCSC`;
- from a dense GPU array, dropping its zeros, with `sparse(A; fmt=:csc)` or the format's
  constructor (`GPUSparseMatrixCSR(A)`); the index type defaults to `Int`;
- to a dense array on the device, with `copyto!(similar(nonzeros(A), T, size(A)), A)`;
- transposes: `transpose(A)` and `adjoint(A)` stay lazy, `copy(transpose(A))` and
  `permutedims(A)` materialize them in the same format, and a format constructor
  (`GPUSparseMatrixCSC(transpose(A))`) in another one;
- between host and device, with `adapt`. `adapt(MtlArray, S)` and `adapt(Array, A)` move
  the storage and keep the format, element and index type (a CSC matrix stays CSC, and
  comes back as a `SparseMatrixCSC`, or as a `GPUSparseMatrixCSC` of host vectors if its
  pointers and indices are of different types); adapting never densifies. `adapt(T, S)` with a
  sparse type `T` calls the constructor `T(S)`.

The generic types cannot be constructed from host arrays, because they do not determine
where to store the result: use a back-end alias, `adapt`, or the back-end's adaptor.

A back-end can choose another default index type with `GPUArrays.sparse_indtype`: CUDA.jl and
AMDGPU.jl use `Cint`, as they did before GPUArrays 13.

### Supported operations

Beyond construction, transfer and conversion, the formats support products with dense
and sparse arrays (including `Transpose`, `Adjoint`, `Symmetric` and `Hermitian`
wrappers, `Diagonal` and `UniformScaling`), broadcasting and `map`, reductions, `norm`
and `opnorm`, `dot`, `kron`, `exp`, indexing with scalars, ranges and logical masks,
`hcat` and `vcat`, `==` (comparing values, so stored zeros do not matter), `fkeep!` and
`dropzeros`, `triu`/`tril` and the structural predicates, `diag` and `tr`, `reshape`
and `vec`, and assembly from coordinates with `sparse` and `sparsevec`.

The elements can also be small matrices or vectors, such as an `SMatrix`. `transpose` and
`adjoint` then apply to the elements too, as in LinearAlgebra, while `permutedims` leaves them as
they are. Conversions, broadcasts, sums, `dot` and most products work for these. Operations with
`Symmetric` and `Hermitian` matrices of them, norms and triangular solves throw an error, and so do
products with a transposed `Diagonal`, or with a transposed dense matrix of blocks that aren't
square on the left.

Some semantics differ from SparseArrays:

- which entries a result stores is not part of the interface. Broadcasts currently store the
  union of the entries of their operands, so `A .* B` and `A - A` can contain stored zeros that
  SparseArrays would leave out. Use `dropzeros!` to remove them;
- a broadcast that does not preserve zeros, or over dense arguments, returns a dense GPU
  array rather than a sparse one, and cannot be stored into a sparse array in place;
- a product of a sparse matrix with a sparse vector treats the implicit zeros of the vector like
  stored ones, which matters if the matrix contains `Inf` or `NaN`;
- `opnorm` supports the 1- and `Inf`-norm;
- a broadcast cannot combine sparse vectors with sparse matrices, or expand a sparse
  operand along a dimension of length one;
- `reshape` copies instead of sharing storage, and individual entries cannot be set;
- `copyto!` between sparse arrays requires equal sizes, also when one of them is on the host;
- `sparse(I, J, V, m, n, combine)` combines repeated coordinates in input order, but
  without a defined parenthesization: `combine` must be associative, though it need not
  commute. Floating-point results may differ from the host, between back-ends and between runs;
- `hash` and `blockdiag` are not implemented, and neither are triangular solves
  without a vendor library.

### Migrating from GPUArrays 12

GPUArrays 12 only defined abstract sparse types, which back-ends subtyped, and hooks
(`dense_array_type`, `sparse_array_type`, `csc_type`, `csr_type`, `coo_type`,
`_sptranspose`, `_spadjoint`) and device types (`GPUSparseDeviceVector`, ...) that they
implemented. All of these are gone. `AbstractGPUSparseMatrixCSR`,
`AbstractGPUSparseMatrixCSC` and `AbstractGPUSparseMatrixCOO` remain as deprecated names
for the concrete formats, so that methods dispatching on them keep working, but they can
no longer be subtyped, and the types they name have more parameters. The `nnz` field is
replaced by the `nnz` function, and the index field of sparse vectors is `nzInd`.

### Reference

```@docs
GPUArrays.AbstractGPUSparseArray
GPUArrays.GPUSparseMatrixCSR
GPUArrays.GPUSparseMatrixCSC
GPUArrays.GPUSparseMatrixCOO
GPUArrays.GPUSparseVector
GPUArrays.check_structure
GPUArrays.sparse_mv!
GPUArrays.sparse_mm!
GPUArrays.sparse_gemm
GPUArrays.sparse_sv!
GPUArrays.sparse_indtype
GPUArrays.sparse_cache
GPUArrays.reset_sparse_cache!
GPUArrays.generic_regroup
GPUArrays.generic_expand
GPUArrays.generic_assemble
GPUArrays.generic_spmv!
GPUArrays.generic_spmm!
GPUArrays.generic_spgemm
```

## Caching Allocator

```@docs
GPUArrays.@cached
GPUArrays.@uncached
GPUArrays.is_cached_storage
```
