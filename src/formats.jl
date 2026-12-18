# Matrix format interface.
#
# The setup works on compressed sparse matrices. Slice `s` of such a matrix `A`, a column
# of a `SparseMatrixCSC` or a row of a row-major format, stores the entries
# `nzrange(A, s)` with values `nonzeros(A)` and sorted indices `nzindex(A, k)` along the
# other dimension. Besides `nzrange`, `nonzeros`, `nnz`, `copy`, `rmul!` and `mul!` with a
# vector, a format implements the functions of this file, the materialized `adjoint`,
# `default_symmetry` and `setup_smoother` for the smoothers it supports.

"""
    setup_matrix(A)

The matrix on which the hierarchy of `A` is set up. It becomes the finest level.
"""
setup_matrix(A::SparseMatrixCSC) = A

"""
    coarse_solver_matrix(A)

`A` as the `SparseMatrixCSC` from which the coarse solver is constructed.
"""
coarse_solver_matrix(A::SparseMatrixCSC) = A

"""
    isrowmajor(A)

Whether the compressed slices of `A` are its rows.
"""
isrowmajor(::SparseMatrixCSC) = false

"""
    nzindex(A, k)

Index of the `k`-th stored entry of `A` within its compressed slice.
"""
Base.@propagate_inbounds nzindex(A::SparseMatrixCSC, k) = rowvals(A)[k]

"""
    with_nonzeros(A, vals)

Matrix with the stored values `vals` that shares the sparsity structure of `A`.
"""
with_nonzeros(A::SparseMatrixCSC, vals) = SparseMatrixCSC(size(A)..., SparseArrays.getcolptr(A), rowvals(A), vals)

"""
    compressed(A, nslices, n, ptr, idx, vals)

Matrix in the format of `A` with `nslices` compressed slices of length `n`. Slice `s`
stores the entries `ptr[s]:ptr[s+1]-1` of the indices `idx` and the values `vals`.
"""
compressed(::SparseMatrixCSC, nslices, n, ptr, idx, vals) = SparseMatrixCSC(n, nslices, ptr, idx, vals)

"""
    sparse_like(A, I, J, V, m, n)

`m`×`n` matrix in the format of `A` with the values `V` at the rows `I` and columns `J`.
"""
sparse_like(::SparseMatrixCSC, I, J, V, m, n) = sparse(I, J, V, m, n)

"""
    drop_zeros!(A)

Remove the stored zeros of `A`.
"""
drop_zeros!(A::SparseMatrixCSC) = dropzeros!(A)

"""
    transfer_adjoint(P)

Adjoint of the transfer operator `P` in the form in which a level stores it. Its type is
`transfer_adjoint_type(typeof(P))`.
"""
transfer_adjoint(P::SparseMatrixCSC) = P'
transfer_adjoint_type(::Type{TA}) where {T, TA <: SparseMatrixCSC{T}} = Adjoint{T, TA}

"""
    sparse_product(A, B)
    sparse_difference(A, B)
    rap(R, A, P)

`A * B`, `A - B` and `R * A * P` in the format of the arguments.
"""
sparse_product(A, B) = A * B
sparse_difference(A, B) = A - B
rap(R, A, P) = R * A * P

"""
    apply_operator!(y, A, x)

Store `A * x` in `y`, where `x` and `y` hold one right-hand side per column.
"""
apply_operator!(y, A, x) = mul!(y, A, x)

nslices(A) = size(A, isrowmajor(A) ? 1 : 2)

# Row and column of the stored entry `k` of slice `s`.
Base.@propagate_inbounds nzrow(A, s, k) = isrowmajor(A) ? s : nzindex(A, k)
Base.@propagate_inbounds nzcol(A, s, k) = isrowmajor(A) ? nzindex(A, k) : s

# Stored value `k` of a matrix whose compressed slices are swept as its rows. The columns
# of a Hermitian column-major matrix are its conjugated rows.
Base.@propagate_inbounds rowvalue(A, k) = isrowmajor(A) ? nonzeros(A)[k] : conj(nonzeros(A)[k])

# Matrix in the format of `A` whose compressed slices are the rows of `A`, conjugated
# unless the format is row-major. A Hermitian matrix is such a matrix itself.
by_rows(A) = isrowmajor(A) ? A : adjoint(A)
by_rows(A::Adjoint{<:Any, <:SparseMatrixCSC}) = adjoint(A)
by_rows(A, ::NoSymmetry) = by_rows(A)
by_rows(A, ::HermitianSymmetry) = A
