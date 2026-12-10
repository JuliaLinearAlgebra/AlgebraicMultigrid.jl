using AlgebraicMultigrid, SparseArrays, LinearAlgebra
using Test
import AlgebraicMultigrid as AMG

include("elasticity_problems.jl")

@testset "Energy-minimizing smoothed aggregation" begin
    @testset "Prolongation smoother" begin
        A = float.(poisson((30, 30)))
        B = 1 .+ 0.1 .* rand(size(A, 1))
        S, _ = SymmetricStrength()(A)
        T, Bc = fit_candidates(StandardAggregation()(S), B)

        @testset "degree $degree" for degree in 0:2
            P = EnergyProlongation(degree = degree)(A, T, S, Bc)
            @test size(P) == size(T)
            @test P * Bc ≈ B
        end

        @test EnergyProlongation(maxiter = 0)(A, T, S, Bc) ≈ T
        nnzs = [nnz(EnergyProlongation(degree = d)(A, T, S, Bc)) for d in 0:2]
        @test nnzs[1] == nnz(T)
        @test issorted(nnzs) && allunique(nnzs)
        energies = [energy(A, EnergyProlongation(maxiter = k)(A, T, S, Bc)) for k in 0:3]
        @test issorted(energies, rev = true) && allunique(energies)

        P = EnergyProlongation(degree = 2)(A, T, S, Bc)
        @testset "$name" for (name, smooth) in (
                "prefilter" => EnergyProlongation(degree = 2, prefilter = RowFilter(θ = 0.3)),
                "postfilter" => EnergyProlongation(degree = 2, postfilter = RowFilter(θ = 0.3)),
            )
            Pf = smooth(A, T, S, Bc)
            @test nnz(Pf) < nnz(P)
            @test Pf * Bc ≈ B
        end
    end

    @testset "All rigid body modes are interpolated exactly" begin
        A, B = elasticity_3d(6, 3, 3)
        S, _ = SymmetricStrength()(A)
        T, Bc = fit_candidates(StandardAggregation()(S), B)
        P = EnergyProlongation()(A, T, S, Bc)
        @test P * Bc ≈ B
        @test energy(A, P) < energy(A, T)
    end

    @testset "Node-wise aggregation" begin
        A, B = elasticity_2d(24, 6)
        S, _ = SymmetricStrength()(A)
        aggregates = size(StandardAggregation()(AMG.amalgamate(S, 2)), 1)
        ml = smoothed_aggregation(A; B = B, dofs_per_node = 2)
        @test size(ml.levels[1].P, 2) == 3 * aggregates
        @test all(size(level.A, 1) % 3 == 0 for level in ml.levels[2:end])
    end

    @testset "Solver" begin
        @testset "Poisson $sz" for sz in ((60, 60), (15, 15, 15))
            A = float.(poisson(sz))
            b = A * ones(size(A, 1))
            x, residuals = solve(A, b, SmoothedAggregationAMG(), smooth = EnergyProlongation(), reltol = 1e-8, log = true)
            _, residuals_jacobi = solve(A, b, SmoothedAggregationAMG(), reltol = 1e-8, log = true)
            @test norm(A * x - b) / norm(b) < 1e-7
            @test length(residuals) <= length(residuals_jacobi)
        end

        @testset "elasticity $name" for (name, (A, B), m) in (
                ("2D", elasticity_2d(48, 12), 2), ("3D", elasticity_3d(12, 4, 4), 3))
            b = A * ones(size(A, 1))
            ml = smoothed_aggregation(A; B = B, dofs_per_node = m, smooth = EnergyProlongation())
            x, residuals = AMG._solve(ml, b, reltol = 1e-8, log = true)
            _, residuals_jacobi = AMG._solve(smoothed_aggregation(A; B = B, dofs_per_node = m), b, reltol = 1e-8, log = true)
            @test norm(A * x - b) / norm(b) < 1e-7
            @test length(residuals) <= 25
            @test length(residuals) < length(residuals_jacobi)
        end

        @testset "index and value types follow the matrix" begin
            A, B = elasticity_2d(12, 4)
            A = SparseMatrixCSC{Float32, Int32}(A)
            for smooth in (EnergyProlongation(), JacobiProlongation(4.0f0 / 3))
                ml = @inferred smoothed_aggregation(A; B = Float32.(B), dofs_per_node = 2, smooth = smooth)
                @test ml.levels[1].P isa SparseMatrixCSC{Float32, Int32}
            end
        end
    end
end
