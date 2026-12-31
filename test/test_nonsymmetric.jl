# Regression tests for https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl/issues/95:
# a plain (unwrapped) non-symmetric matrix must not be handled as if it were symmetric.
using AlgebraicMultigrid, SparseArrays, LinearAlgebra, IterativeSolvers
using Test
import AlgebraicMultigrid as AMG

# 2D convection-diffusion -Δu + c⋅∇u on an n×n grid, first-order upwind convection.
function convection_diffusion_2d(n; c = (60.0, 30.0))
    h = 1 / (n + 1)
    idx(i, j) = (j - 1) * n + i
    I, J, V = Int[], Int[], Float64[]
    for j in 1:n, i in 1:n
        k = idx(i, j)
        push!(I, k); push!(J, k); push!(V, 4 / h^2 + (abs(c[1]) + abs(c[2])) / h)
        for (di, dj, cc) in ((-1, 0, c[1]), (1, 0, -c[1]), (0, -1, c[2]), (0, 1, -c[2]))
            ii, jj = i + di, j + dj
            (1 <= ii <= n && 1 <= jj <= n) || continue
            push!(I, k); push!(J, idx(ii, jj)); push!(V, -1 / h^2 - max(cc, 0) / h)
        end
    end
    return sparse(I, J, V, n^2, n^2)
end

@testset "Non-symmetric matrices (issue #95)" begin
    A = convection_diffusion_2d(32)
    @test !issymmetric(A)
    b = A * ones(size(A, 1))

    @testset "Default symmetry follows the matrix" begin
        @test AMG.default_symmetry(A) isa AMG.NoSymmetry
        @test AMG.default_symmetry(poisson(10)) isa AMG.HermitianSymmetry
    end

    @testset "Smoother call without a symmetry hint smooths A, not Aᵀ" begin
        x = zeros(size(A, 1))
        GaussSeidel(ForwardSweep())(A, x, b)
        # One forward Gauss-Seidel sweep from zero solves the lower triangle of A.
        @test x ≈ LowerTriangular(Matrix(A)) \ b
    end

    @testset "$name converges with default settings" for (name, solver) in (
        ("ruge_stuben", ruge_stuben),
        ("smoothed_aggregation", smoothed_aggregation),
    )
        ml = solver(A)
        x, residuals = AMG._solve(ml, b; maxiter = 30, reltol = 1e-8, log = true)
        @test residuals[end] < 1e-8 * norm(b)
        @test norm(A * x - b) < 1e-6 * norm(b)
    end
end

# 3D convection-diffusion -εΔu + (1, 1, 1)⋅∇u on an n×n×n grid, first-order upwind convection.
function convection_diffusion_3d(n, ε)
    h = 1 / (n + 1)
    Id = sparse(1.0I, n, n)
    D = spdiagm(-1 => fill(-ε - h, n - 1), 0 => fill(2ε + h, n), 1 => fill(-ε, n - 1))
    return kron(Id, Id, D) + kron(Id, D, Id) + kron(D, Id, Id)
end

@testset "Petrov-Galerkin smoothed aggregation" begin
    pg = (smooth = JacobiProlongation(1.0), petrov_galerkin = true)
    tridiag(a, b, c) = spdiagm(-1 => fill(a, 499), 0 => fill(b, 500), 1 => fill(c, 499))

    @testset "Restriction is smoothed with Aᵀ" begin
        A = tridiag(-4.0, 5.0, -1.0)
        # Without candidate improvement, T comes from the constant vector.
        keep_candidates = (A, B, b, symmetry) -> nothing
        ml = @inferred smoothed_aggregation(A; pg..., improve_candidates = keep_candidates)
        level = first(ml.levels)
        S, _ = SymmetricStrength()(A, false)
        T, _ = fit_candidates(StandardAggregation()(S), ones(size(A, 1)))
        # One Jacobi step, damped by the absolute row sums of the matrix it smooths with.
        jacobi(M) = T - Diagonal(1 ./ vec(sum(abs, M; dims = 2))) * M * T
        @test level.P ≈ jacobi(A)
        @test level.R ≈ jacobi(sparse(A'))'
        @test !(level.R ≈ level.P')
    end

    @testset "Off by default, no effect on symmetric matrices" begin
        A = convection_diffusion_2d(32)
        @test all(l -> l.R == l.P', smoothed_aggregation(A).levels)
        A = poisson((20, 20))
        ref = smoothed_aggregation(A; smooth = JacobiProlongation(1.0))
        ml = smoothed_aggregation(A; pg...)
        @test all(l -> l[1].R == l[2].R, zip(ml.levels, ref.levels))
    end

    @testset "Works with any prolongation smoother" begin
        A = tridiag(-4.0, 5.0, -1.0)
        jacobi = JacobiProlongation(1.0)
        custom(A, T, S, B) = jacobi(A, T, S, B)
        ml = smoothed_aggregation(A; smooth = custom, petrov_galerkin = true)
        ref = smoothed_aggregation(A; pg...)
        @test all(l -> l[1].R == l[2].R, zip(ml.levels, ref.levels))
    end

    @testset "`degree` and `weighting` are used" begin
        A = tridiag(-4.0, 5.0, -1.0)
        T = sparse(1.0I, 500, 500)
        @test JacobiProlongation(1.0; degree = 0)(A, T, 1, 1) == T
        P1 = JacobiProlongation(1.0)(A, T, 1, 1)
        @test JacobiProlongation(1.0; degree = 2)(A, T, 1, 1) ≈ P1 * P1
        Pd = JacobiProlongation(1.0; weighting = AMG.DiagonalWeighting())(A, T, 1, 1)
        @test !(Pd ≈ P1)
    end

    @testset "$name converges" for (name, A) in (
        ("tridiag(500, -4, 5, -1)", tridiag(-4.0, 5.0, -1.0)),   # diverges by default
        ("tridiag(500, -9, 10, -1)", tridiag(-9.0, 10.0, -1.0)), # diverges by default
        ("tridiag(500, -2, 4, -1)", tridiag(-2.0, 4.0, -1.0)),   # diverges with ω = 4/3
        ("3D convection-diffusion", convection_diffusion_3d(16, 1e-2)),
    )
        b = A * ones(size(A, 1))
        ml = smoothed_aggregation(A; pg...)
        x = AMG._solve(ml, b; maxiter = 30, reltol = 1e-8)
        @test norm(A * x - b) <= 1e-7 * norm(b)
        x, history = gmres(A, b; Pl = aspreconditioner(ml), reltol = 1e-8, maxiter = 30, log = true)
        @test history.isconverged && norm(A * x - b) <= 1e-7 * norm(b)
    end
end
