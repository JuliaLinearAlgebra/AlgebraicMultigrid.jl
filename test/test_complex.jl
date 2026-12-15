using AlgebraicMultigrid, SparseArrays, LinearAlgebra, Random
using Test
import AlgebraicMultigrid as AMG

# Hermitian positive definite with complex entries: periodic 2D Laplacian with a phase θ per bond.
function twisted_laplacian(n, θ)
    S = spdiagm(n, n, -1 => ones(n - 1), n - 1 => ones(1))
    T = 2I - cis(θ) * S - cis(-θ) * S'
    return kron(T, sparse(I, n, n)) + kron(sparse(I, n, n), T)
end

# Complex symmetric, not Hermitian: diffusion with a complex, anisotropic coefficient.
complex_diffusion(n) = poisson((n, n)) + 0.5im * kron(sparse(I, n, n), poisson(n))

function dense_preconditioner(ml)
    n = size(ml.levels[1].A, 1)
    p = aspreconditioner(ml)
    return reduce(hcat, [p \ Vector{ComplexF64}(I[1:n, j]) for j in 1:n])
end

@testset "Complex-valued problems" begin
    Ah = twisted_laplacian(16, 0.05) + 0.01I
    As = complex_diffusion(16)
    An = As + sparse([1], [2], [1.0im], size(As)...)
    u = rand(Xoshiro(1337), ComplexF64, size(Ah, 1))

    @testset "Default symmetry follows the matrix" begin
        @test AMG.default_symmetry(Ah) isa AMG.HermitianSymmetry
        @test AMG.default_symmetry(As) isa AMG.ComplexSymmetry
        @test AMG.default_symmetry(An) isa AMG.NoSymmetry
    end

    @testset "$(nameof(typeof(sym))) smoother path matches the general one with $smoother" for
        (A, sym) in ((Ah, AMG.HermitianSymmetry()), (As, AMG.ComplexSymmetry())),
        smoother in (AMG.Jacobi(4 / 5, iter = 2), GaussSeidel(iter = 2), SOR(0.5; iter = 2))

        b = A * u
        x_fast = zero(u)
        AMG.smooth!(x_fast, AMG.setup_smoother(smoother, A, sym), b)
        x_general = zero(u)
        AMG.smooth!(x_general, AMG.setup_smoother(smoother, A, AMG.NoSymmetry()), b)
        @test x_fast ≈ x_general
    end

    @testset "$(nameof(amg)) is invariant to a global phase (θ = $θ)" for amg in (ruge_stuben, smoothed_aggregation),
        θ in (π / 4, π / 2, 3π / 4, π)

        K = poisson((16, 16))
        A = θ == π / 2 ? im * K : cis(θ) * K
        x, residuals = AMG._solve(amg(A), A * u; log = true, reltol = 1e-10)
        _, residuals_K = AMG._solve(amg(K), K * real(u); log = true, reltol = 1e-10)
        @test x ≈ u
        @test length(residuals) <= length(residuals_K) + 1
        @test residuals isa Vector{Float64}
    end

    @testset "$name matrix with $(nameof(amg))" for (name, A) in (("Hermitian", Ah), ("complex symmetric", As), ("non-symmetric", An)),
        amg in (ruge_stuben, smoothed_aggregation)

        x, residuals = AMG._solve(amg(A), A * u; log = true, reltol = 1e-10)
        @test x ≈ u
        @test length(residuals) <= 25
    end

    @testset "Preconditioner keeps the structure of the matrix with $(nameof(amg))" for amg in (ruge_stuben, smoothed_aggregation)
        Bh = dense_preconditioner(amg(twisted_laplacian(8, 0.05) + 0.01I))
        @test Bh ≈ Bh'
        Bs = dense_preconditioner(amg(complex_diffusion(8)))
        @test Bs ≈ transpose(Bs)
    end

    @testset "Symmetric and Hermitian wrappers with $(nameof(amg))" for amg in (ruge_stuben, smoothed_aggregation)
        @test AMG._solve(amg(Symmetric(As)), As * u; reltol = 1e-10) ≈ u
        @test AMG._solve(amg(Hermitian(Ah)), Ah * u; reltol = 1e-10) ≈ u
    end

    @testset "Linear elasticity with structural damping and real rigid body modes" begin
        @load "lin_elastic_2d.jld2" A b B
        Ac = (1 + 0.1im) * A
        x, residuals = solve(Ac, complex(b), SmoothedAggregationAMG(); log = true, reltol = 1e-10, B = B)
        _, residuals_real = solve(A, b, SmoothedAggregationAMG(); log = true, reltol = 1e-10, B = B)
        @test Ac * x ≈ b
        @test length(residuals) <= length(residuals_real) + 1
    end
end
