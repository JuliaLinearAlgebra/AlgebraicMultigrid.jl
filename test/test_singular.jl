# Coarse solvers must recognize matrices that are singular only up to rounding, without
# dropping the small entries of badly scaled non-singular matrices.
using AlgebraicMultigrid, SparseArrays, LinearAlgebra, Random
using MatrixDepot
using Test
import AlgebraicMultigrid as AMG

@testset "Singular coarse problems" begin
    @testset "Pinv drops singular values at rounding level" begin
        rng = Xoshiro(1)
        U = Matrix(qr(randn(rng, 6, 6)).Q)
        V = Matrix(qr(randn(rng, 6, 6)).Q)
        # σmin/σmax = 5e-15 lies above the default cutoff of `pinv` (n⋅eps ≈ 1.3e-15).
        A = U * Diagonal([4.0, 3.0, 2.0, 1.0, 0.5, 2e-14]) * V'
        x_exact = V[:, 1:5] * [1.0, -2.0, 0.5, 1.5, -1.0]
        # The right-hand side has a rounding-level component outside the range.
        x = zeros(6)
        AMG.Pinv(A)(x, A * x_exact + 2e-14 * U[:, 6])
        @test x ≈ x_exact rtol = 1e-10
    end

    @testset "$(nameof(solver)) is accurate for a badly scaled $T matrix" for
        solver in (AMG.Pinv, AMG.QRSolver), (T, scale) in ((Float64, 1e9), (Float32, 1e4))

        A = SparseMatrixCSC{T, Int}(spdiagm([scale, scale, scale, 1, 1, 1]) + poisson(6))
        x_exact = T[1, -2, 3, -4, 5, -6]
        x = zeros(T, 6)
        solver(A)(x, A * x_exact)
        @test x ≈ x_exact rtol = sqrt(eps(T))
    end

    @testset "neumann(32) with $(nameof(amg)) and $(nameof(cs))" for
        amg in (ruge_stuben, smoothed_aggregation), cs in (AMG.Pinv, AMG.QRSolver)

        A = MatrixDepot.neumann(Float64, 32)   # singular, constant null space
        n = size(A, 1)
        x_exact = rand(Xoshiro(0), n)
        x_exact .-= sum(x_exact) / n
        b = A * x_exact
        x = AMG._solve(amg(A; coarse_solver = cs), b; maxiter = 50, reltol = 1e-10)
        @test norm(A * x - b) <= 1e-9 * norm(b)
        # The solution is unique up to a constant.
        @test x .- sum(x) / n ≈ x_exact rtol = 1e-6
    end
end
