module AlgebraicMultigridSparseMatricesCSRExt

using AlgebraicMultigrid, SparseArrays, SparseMatricesCSR
using LinearAlgebra: mul!
import AlgebraicMultigrid as AMG

const CSR = SparseMatrixCSR{1}

# The arrays of a 1-based CSR matrix are those of its transpose as `SparseMatrixCSC`, so
# both directions share storage.
transposed(A::CSR) = SparseMatrixCSC(size(A, 2), size(A, 1), A.rowptr, A.colval, A.nzval)
untransposed(At::SparseMatrixCSC) = SparseMatrixCSR(transpose(At))

AMG.setup_matrix(A::CSR) = A
AMG.setup_matrix(A::SparseMatrixCSR{Bi, Tv, Ti}) where {Bi, Tv, Ti} = convert(SparseMatrixCSR{1, Tv, Ti}, A)
AMG.coarse_solver_matrix(A::CSR) = copy(transpose(transposed(A)))

AMG.isrowmajor(::SparseMatrixCSR) = true
Base.@propagate_inbounds AMG.nzindex(A::SparseMatrixCSR, k) = colvals(A)[k] + getoffset(A)

AMG.with_nonzeros(A::CSR, vals) = SparseMatrixCSR{1}(size(A)..., A.rowptr, A.colval, vals)
AMG.compressed(::CSR, nslices, n, ptr, idx, vals) = SparseMatrixCSR{1}(nslices, n, ptr, idx, vals)
AMG.sparse_like(::CSR, I, J, V, m, n) = sparsecsr(I, J, V, m, n)
AMG.drop_zeros!(A::CSR) = (dropzeros!(transposed(A)); A)

AMG.adjoint(A::CSR) = untransposed(copy(transposed(A)'))
AMG.transfer_adjoint(P::CSR) = AMG.adjoint(P)
AMG.transfer_adjoint_type(::Type{TA}) where {TA <: CSR} = TA

# (A B)ᵀ = Bᵀ Aᵀ
AMG.sparse_product(A::CSR, B::CSR) = untransposed(transposed(B) * transposed(A))
AMG.sparse_difference(A::CSR, B::CSR) = untransposed(transposed(A) - transposed(B))
AMG.rap(R::CSR, A::CSR, P::CSR) = untransposed(transposed(P) * (transposed(A) * transposed(R)))

AMG.default_symmetry(A::SparseMatrixCSR) = AMG.default_symmetry(transposed(AMG.setup_matrix(A)))

# SparseMatricesCSR multiplies with vectors only.
AMG.apply_operator!(y::AbstractVector, A::SparseMatrixCSR, x::AbstractVector) = mul!(y, A, x)
function AMG.apply_operator!(Y, A::SparseMatrixCSR, X)
    for j in axes(X, 2)
        mul!(view(Y, :, j), A, view(X, :, j))
    end
    return Y
end

# The stored entries of a row are available for every matrix, so the row sweeps apply
# whatever the symmetry.
function AMG.setup_smoother(config::GaussSeidel, A::SparseMatrixCSR, symmetry)
    return AMG.FastGSSmoother(A, config.sweep, config.iter)
end
function AMG.setup_smoother(config::SOR, A::SparseMatrixCSR, symmetry)
    return AMG.FastSORSmoother(A, config.sweep, config.iter, config.ω)
end
function AMG.setup_smoother(config::AMG.Jacobi, A::SparseMatrixCSR, symmetry)
    return AMG.FastJacobiSmoother(A, config.iter, AMG._jacobi_temp(config, A), config.ω)
end

end
