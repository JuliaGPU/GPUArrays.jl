# GPUArrays.jl release history

This document lists the noteworthy changes in GPUArrays.jl releases that back-ends act on,
newest first, aimed at the authors of back-end packages. For the complete list of merged
pull requests, see the [GitHub releases](https://github.com/JuliaGPU/GPUArrays.jl/releases).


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
