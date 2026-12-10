using AlgebraicMultigrid
import AlgebraicMultigrid as AMG

include("elasticity_problems.jl")

function root_node_level(A, B, smooth; dofs_per_node = 1)
    S, _ = SymmetricStrength()(A)
    S = dofs_per_node == 1 ? S : AMG.amalgamate(S, dofs_per_node)
    AggOp, roots = AMG.aggregate_with_roots(StandardAggregation(), S)
    P, Bc = smooth(A, S, AggOp, roots, B, dofs_per_node)
    return P, Bc, roots
end

@testset "Root-node AMG" begin
    @testset "Aggregation returns one root per aggregate" begin
        S, _ = SymmetricStrength()(float.(poisson((20, 20))))
        AggOp, roots = AMG.aggregate_with_roots(StandardAggregation(), S)
        @test AggOp == StandardAggregation()(S)
        @test length(roots) == size(AggOp, 1)
        @test all(AggOp[a, r] == 1 for (a, r) in enumerate(roots))
    end

    @testset "Amalgamation takes the strongest connection per node pair" begin
        S = sparse([1.0 0.2 0.0 0.3; 0.1 1.0 0.5 0.0; 0.0 0.0 1.0 0.4; 0.0 0.7 0.0 1.0])
        @test AMG.amalgamate(S, 2) == [1.0 0.5; 0.7 1.0]
    end

    @testset "Row filter" begin
        Gt = sparse([1.0 0.05; 0.5 1.0; 0.2 0.3; 0.0 0.1])
        @test AMG.filter_rows!(copy(Gt), RowFilter(θ = 0.25)) == [1.0 0.0; 0.5 1.0; 0.0 0.3; 0.0 0.0]
        @test AMG.filter_rows!(copy(Gt), RowFilter(k = 2)) == [1.0 0.0; 0.5 1.0; 0.0 0.3; 0.0 0.0]
        @test AMG.filter_rows!(copy(Gt), RowFilter(k = 1)) == [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
    end

    @testset "Prolongation" begin
        A = float.(poisson((30, 30)))
        n = size(A, 1)
        B = 1 .+ 0.1 .* rand(n, 1)

        @testset "degree $degree" for degree in 0:3
            P, Bc, roots = root_node_level(A, B, EnergyProlongation(degree = degree))
            @test size(P) == (n, length(roots))
            @test P[roots, :] == I
            @test Bc == B[roots, :]
            @test P * Bc ≈ B
        end

        @testset "sparsity pattern grows with the degree" begin
            nnzs = [nnz(first(root_node_level(A, B, EnergyProlongation(degree = d)))) for d in 0:3]
            @test nnzs[1] == n
            @test issorted(nnzs) && allunique(nnzs)
        end

        @testset "energy decreases with the iterations" begin
            energies = [energy(A, first(root_node_level(A, B, EnergyProlongation(maxiter = k)))) for k in 0:4]
            @test issorted(energies, rev = true) && allunique(energies)
        end
    end

    @testset "Energy minimization recovers ideal interpolation in 1D" begin
        A = float.(poisson(10))
        P, _, roots = root_node_level(A, ones(10, 1), EnergyProlongation(maxiter = 20, tol = 1e-14))
        F = setdiff(1:10, roots)
        @test P[F, :] ≈ -(Matrix(A[F, F]) \ Matrix(A[F, roots]))
    end

    @testset "Multiple candidates are interpolated exactly" begin
        n = 50
        A = float.(poisson(n))
        B = [ones(n) collect(1.0:n)]
        P, Bc, roots = root_node_level(A, B, EnergyProlongation(degree = 3))
        @test size(P, 2) == length(roots)
        @test P[roots, :] == I
        @test P * Bc ≈ B
    end

    @testset "Filtering" begin
        A = float.(poisson((30, 30)))
        n = size(A, 1)
        B = 1 .+ 0.1 .* rand(n, 1)
        P, = root_node_level(A, B, EnergyProlongation(degree = 3))
        @testset "$name" for (name, smooth) in (
                "prefilter" => EnergyProlongation(degree = 3, prefilter = RowFilter(θ = 0.3)),
                "postfilter" => EnergyProlongation(degree = 3, postfilter = RowFilter(θ = 0.3)),
                "k largest" => EnergyProlongation(degree = 3, prefilter = RowFilter(k = 3)),
            )
            Pf, Bc, roots = root_node_level(A, B, smooth)
            @test nnz(Pf) < nnz(P)
            @test Pf[roots, :] == I
            @test Pf * Bc ≈ B
        end
        Pk, = root_node_level(A, B, EnergyProlongation(degree = 3, postfilter = RowFilter(k = 3)))
        @test maximum(count(!iszero, Pk, dims = 2)) <= 3
    end

    @testset "Vector problem" begin
        A, B = elasticity_2d(24, 6)
        n = size(A, 1)
        P, Bc, roots = root_node_level(A, B, EnergyProlongation(); dofs_per_node = 2)
        rootdofs = [2r - 2 + c for r in roots for c in 1:2]
        @test size(P) == (n, 2 * length(roots))
        @test P[rootdofs, :] == I
        @test Bc == B[rootdofs, :]
        @test P * Bc[:, 1:2] ≈ B[:, 1:2] rtol = 1e-2

        b = A * ones(n)
        ml = root_node_amg(A; B = B, dofs_per_node = 2, smooth = EnergyProlongation(degree = 4))
        @test all(iseven(size(level.A, 1)) for level in ml.levels)
        x, residuals = AMG._solve(ml, b, reltol = 1e-10, log = true)
        @test norm(A * x - b) / norm(b) < 1e-9
        @test length(residuals) <= 40
    end

    @testset "Solver" begin
        @testset "Poisson $sz" for sz in ((1000,), (60, 60), (15, 15, 15))
            A = float.(poisson(sz))
            b = A * ones(size(A, 1))
            x, residuals = solve(A, b, RootNodeAMG(), reltol = 1e-10, log = true)
            @test norm(A * x - b) / norm(b) < 1e-9
            @test length(residuals) <= 20
            @test AMG.operator_complexity(root_node_amg(A)) < 1.6
        end

        @testset "candidates as vector, matrix or default" begin
            A = float.(poisson((20, 20)))
            n = size(A, 1)
            b = A * ones(n)
            x = solve(A, b, RootNodeAMG(), maxiter = 1)
            @test solve(A, b, RootNodeAMG(), maxiter = 1, B = ones(n)) == x
            @test solve(A, b, RootNodeAMG(), maxiter = 1, B = ones(n, 1)) == x
        end

        @testset "index and value types follow the matrix" begin
            A = SparseMatrixCSC{Float32, Int32}(poisson((20, 20)))
            ml = @inferred root_node_amg(A)
            @test ml.levels[1].P isa SparseMatrixCSC{Float32, Int32}
        end

        @testset "filtering reduces the operator complexity" begin
            A = float.(poisson((60, 60)))
            b = A * ones(size(A, 1))
            ml = root_node_amg(A, smooth = EnergyProlongation(degree = 3))
            mlf = root_node_amg(A, smooth = EnergyProlongation(degree = 3,
                prefilter = RowFilter(θ = 0.2), postfilter = RowFilter(θ = 0.2)))
            @test AMG.operator_complexity(mlf) < AMG.operator_complexity(ml)
            x = AMG._solve(mlf, b, reltol = 1e-10)
            @test norm(A * x - b) / norm(b) < 1e-9
        end
    end
end
