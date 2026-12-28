# GPUArrays.jl release history

This document lists the noteworthy changes in GPUArrays.jl releases that back-ends act on,
newest first, aimed at the authors of back-end packages. For the complete list of merged
pull requests, see the [GitHub releases](https://github.com/JuliaGPU/GPUArrays.jl/releases).


## v13.0.1

- COO matrices constructed from unsorted coordinates give correct results again when they are
  converted to another format, broadcast out of place, multiplied with a sparse matrix, or sliced into a vector.
  These operations, and conversions to dense arrays, now sort the entries if needed, and combine
  repeated ones. Products with dense arrays and scalar indexing still require sorted entries.
- Sparse arrays can be constructed from wrapped GPU arrays, such as a transpose or a view, and from
  `Symmetric`, `Hermitian` and triangular sparse matrices.


## v13.0

GPUArrays implements sparse arrays itself. `GPUSparseVector` and `GPUSparseMatrixCSR`, `CSC` and
`COO` are concrete types, parametrized on the dense vectors that store them and used in kernels
as they are. All operations but triangular solves have a portable implementation. Every back-end supports
them without writing any code; see the interface documentation for what it can add.

*Breaking changes for back-ends*:

- `AbstractGPUSparseMatrixCSR`, `CSC` and `COO` are deprecated names of the concrete types and
  can't be subtyped anymore. Replace a back-end's own structs by aliases such as
  `const CuSparseMatrixCSR{Tv,Ti} =
  GPUSparseMatrixCSR{Tv,Ti,<:CuVector{Ti},<:CuVector{Ti},<:CuVector{Tv}}`, where the first vector
  type is that of the pointers.
  The structs are immutable, `nnz` is a function instead of a field, and the indices of a sparse
  vector are in `nzInd`. Indices have to be sorted and unique.
- `AbstractGPUSparseMatrixBSR` is removed. Block-sparse and other formats subtype
  `AbstractGPUSparseMatrix` directly.
- The hooks `dense_array_type`, `dense_vector_type`, `sparse_array_type`, `csc_type`,
  `csr_type`, `coo_type`, `_sptranspose` and `_spadjoint` are removed, and so are the
  `GPUSparseDevice*` types.
- Vendor libraries are called through new hooks, like the `blas_*` ones for dense arrays:
  `GPUArrays.sparse_mv!`, `sparse_mm!`, `sparse_gemm`, `sparse_sv!` and `sparse_sm!`. Move
  methods of `mul!`, `*` and `generic_trimatdiv!` for sparse matrices there.
- State that a vendor library can reuse between operations on a matrix goes in an object that a
  method of `GPUArrays.sparse_cache` creates, and that `GPUArrays.sparse_cache(A)` returns.
- `sparse_sv!` and `sparse_sm!` are not called for a matrix without stored entries, so they don't
  need to handle one.
- The elements of a sparse array can be blocks, such as an `SMatrix`. Methods of the hooks should
  name the element types that the vendor library supports. Code that reads the buffers of a CSR
  matrix as those of a CSC matrix gets `permutedims(A)`, which only equals `transpose(A)` if the
  elements are numbers.

The testsuite's `sparse_types` is gone as well: the tests run for every array type.

## v12.5

`det`, `logdet` and `logabsdet` of an `LU` or `Cholesky` whose factors are an `AnyGPUMatrix`,
and `logabsdet` of a triangular `AnyGPUMatrix`, reduce over the diagonal on the device instead
of indexing it element by element. With a back-end's `lu`, this also makes `det`, `logdet` and
`logabsdet` of a GPU matrix work. Back-ends can delete their own methods for these, such as
Metal's for `MPSSolveFloat` factorizations. Like LinearAlgebra's, the `Cholesky` methods don't
check whether the factorization succeeded; Metal's return zero and `-Inf` when it didn't.

## v12.4

`dot` works for every pair of `AnyGPUArray`s, i.e. GPU arrays and their wrappers (triangular,
`Symmetric`, `Hermitian`, `Diagonal`, adjoints, views, reshapes, ...), including mixed pairs,
instead of falling back to LinearAlgebra's element-by-element loop. Back-ends can delete their
own `dot` methods for wrapped arrays, such as those for `Symmetric` and `Hermitian` matrices.
Their methods for strided arrays still take precedence in some cases and should become
`GPUArrays.blas_dot` methods.

`GPUArrays.blas_dot` and `blas_dotu` are also called with operands that alias, e.g. for
`dot(x, x)`. `A' + B'` and `A' - B'` use `GPUArrays.blas_geam!` too, and `axpy!` and `axpby!`
accept operands of the same length but different shapes.

## v12.3

GPUArrays now implements the LinearAlgebra methods that back-ends used to define in front of
their vendor BLAS: the storage-level `mul!` methods, `generic_trimatmul!` and the other
triangular products and solves, triangular `inv`, `Diagonal` products, division, `inv` and
`norm`, matrix additions with a transposed operand, `transpose!`/`adjoint!`, and `rmul!`,
`dot`, `transpose(x) * y`, `norm`, `BLAS.asum`, `axpy!`, `axpby!` and `rotate!`. They check
dimensions and operand layouts, handle `false` as a strong zero, accept strided views, and
call new `GPUArrays.blas_*` hooks (`blas_gemm!`, `blas_trsm!`, `blas_dot`, ...; see the
interface documentation) whose defaults use GPUArrays' kernels.

Back-ends should implement the hooks with their vendor library and delete their own methods
for these operations, which would keep winning dispatch. This also fixes cases where those
methods differ from LinearAlgebra, e.g. `rmul!(x, false)` and `axpby!(α, x, false, y)`
propagating NaNs, mixed unit-triangular products throwing, and BLAS 1 calls on views that
vendor libraries cannot address.

## v12.1

GPUArrays defines `Base.dataids` and `Base.mightalias` for every `AbstractGPUArray`. A
back-end that implements the new `GPUArrays.memory_location` hook (the coordinate of an
array's allocation, normally its address, and its byte offset into it) gets precise alias
detection: disjoint views of one buffer don't alias, empty arrays alias nothing on every
Julia version, and `SubArray`s of two such arrays are compared without converting their
parents to pointers. Arrays wrapped in a `SubArray` or other wrapper are still compared by
allocation, which is conservative. Back-ends should implement the hook and delete their own
`dataids` and `mightalias` methods, which would keep winning dispatch.

## v12.0

Base's reductions, sorting, scans, `findall`, logical indexing and `reverse` are now
implemented once for every `AnyGPUArray`, on top of
[AcceleratedKernels.jl](https://github.com/JuliaGPU/AcceleratedKernels.jl) (AK) 0.5. A
back-end gets all of them by defining nothing beyond the array interface and a
KernelAbstractions back-end, and they follow Base's semantics: stable sorting by default,
`init` applied once, no neutral element needed, Base's result types, empty results and
errors.

*Breaking changes for back-ends*:

- The `GPUArrays.mapreducedim!` hook is removed and GPUArrays no longer picks neutral
  elements. Every Base reduction goes to AK directly. Back-ends must delete their methods
  for the hook, together with the reduction kernels only it used.
- `GPUArrays.default_rng` and the deprecated `RNG(state::AbstractGPUArray)` and
  `seed!(rng, ::Vector{UInt32})` methods are removed. Construct the RNG with `RNG{AT}()`
  and seed it with an integer.
- KernelAbstractions 0.9.43 or later and Adapt 4.7.3 or later are required.

*What back-ends should delete*:

Methods narrower than GPUArrays' keep winning dispatch, so a back-end that keeps its own
`findall`, `to_index`/`to_indices`, `_accumulate!`/`accumulate`, `sort!`/`sortperm!`/
`partialsort!`, or `reverse!` bypasses GPUArrays' Base conformance, and some of those
methods are ambiguous with GPUArrays' (e.g. `findall(f, ::MyArray)` against
`findall(::Fix2{typeof(in)}, ::AnyGPUArray)`). Delete them.

A vendor sort or scan (e.g. one built on MPSGraph) can stay as a fast path, as long as it
falls back to GPUArrays' method for the cases it doesn't handle and accepts AK's
algorithm objects (`alg=AK.MergeSort()` etc.). There is no extension point for vendor
reductions; `GPUArrays._ak_mapreducedim!` is internal.

*Known regressions*:

- Small reductions along `dims` can be slower than the back-ends' own kernels were (up to
  about 4× for a 1000×10 array on CUDA), while large ones are faster. This is tracked in
  [AcceleratedKernels.jl#135](https://github.com/JuliaGPU/AcceleratedKernels.jl/issues/135).

JLArrays 0.4.0 is the matching release of the reference back-end.
