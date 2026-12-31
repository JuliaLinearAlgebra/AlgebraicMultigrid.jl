# Hierarchies of `SparseMatrixCSR` matrices are checked against those of the same matrix as `SparseMatrixCSC`.
using AlgebraicMultigrid, SparseArrays, SparseMatricesCSR, LinearAlgebra, LinearSolve, JLD2
using Test
import AlgebraicMultigrid as AMG

@testset "SparseMatricesCSR extension" begin

csr(A, Bi = 1) = SparseMatrixCSR{Bi}(transpose(sparse(transpose(A))))

n = 12
Asym = poisson((n, n))
# Upwinded convection makes the matrix non-symmetric.
Anonsym = Asym + spdiagm(-1 => fill(-0.5, n^2 - 1))
b = rand(n^2)

@testset "$solver, $name matrix, $Bi-based" for solver in (ruge_stuben, smoothed_aggregation),
        (name, A) in (("symmetric", Asym), ("non-symmetric", Anonsym)), Bi in (0, 1)
    Acsr = csr(A, Bi)
    ml = @inferred solver(Acsr)
    ref = solver(A)

    # The hierarchy is stored 1-based; a 1-based matrix is its finest level.
    TA = SparseMatrixCSR{1, Float64, Int}
    @test Bi == 1 ? ml.levels[1].A === Acsr : ml.levels[1].A == Acsr
    @test length(ml) == length(ref) > 1
    for (level, reflevel) in zip(ml.levels, ref.levels)
        @test level isa AMG.Level{TA, TA, TA}
        @test Matrix(level.A) ≈ Matrix(reflevel.A)
        @test Matrix(level.P) ≈ Matrix(reflevel.P)
        @test Matrix(level.R) ≈ Matrix(reflevel.R)
    end
    @test Matrix(ml.final_A) ≈ Matrix(ref.final_A)

    @test AMG._solve(ml, b; maxiter = 3) ≈ AMG._solve(ref, b; maxiter = 3)
    p = aspreconditioner(ml)
    @test (@inferred ldiv!(zero(b), p, b)) ≈ aspreconditioner(ref) \ b
end

@testset "$smoother" for smoother in (
    AMG.Jacobi(0.5, iter = 2),
    GaussSeidel(ForwardSweep(), 2),
    GaussSeidel(BackwardSweep(), 2),
    GaussSeidel(SymmetricSweep(), 2),
    SOR(0.8, ForwardSweep(), 2),
    SOR(0.8, BackwardSweep(), 2),
    SOR(0.8, SymmetricSweep(), 2),
), Bi in (0, 1)
    x, xref = zero(b), zero(b)
    smoother(csr(Anonsym, Bi), x, b)
    smoother(Anonsym, xref, b)
    @test x ≈ xref
end

function test_same_hierarchy(ml, ref)
    @test length(ml) == length(ref) > 1
    for (level, reflevel) in zip(ml.levels, ref.levels)
        @test Matrix(level.A) ≈ Matrix(reflevel.A)
        @test Matrix(level.P) ≈ Matrix(reflevel.P)
        @test Matrix(level.R) ≈ Matrix(reflevel.R)
    end
    @test Matrix(ml.final_A) ≈ Matrix(ref.final_A)
end

@testset "Near null space matrix, $Bi-based" for Bi in (0, 1)
    A, f, B = load(joinpath(@__DIR__, "lin_elastic_2d.jld2"), "A", "b", "B")
    ml = smoothed_aggregation(csr(A, Bi); B = B)
    test_same_hierarchy(ml, smoothed_aggregation(A; B = B))
    @test A * AMG._solve(ml, f; reltol = 1e-10) ≈ f
end

@testset "Petrov-Galerkin restriction, $Bi-based" for Bi in (0, 1)
    kwargs = (smooth = JacobiProlongation(1.0), petrov_galerkin = true)
    ml = smoothed_aggregation(csr(Anonsym, Bi); kwargs...)
    test_same_hierarchy(ml, smoothed_aggregation(Anonsym; kwargs...))
end

# Hermitian with complex entries: unitary diagonal scaling of the Poisson matrix
D = spdiagm(cis.(1:n^2))
Aherm = D' * poisson(ComplexF64, (n, n)) * D
Aherm = (Aherm + Aherm') / 2

@testset "Complex $name matrix, $Bi-based" for (name, A) in (
        ("Hermitian", Aherm), ("non-Hermitian", Aherm + 0.3im * I)), Bi in (0, 1)
    Acsr = csr(A, Bi)
    f = A * cis.(0.3 .* (1:n^2))
    ml, ref = ruge_stuben(Acsr), ruge_stuben(A)
    test_same_hierarchy(ml, ref)
    @test AMG._solve(ml, f; maxiter = 3) ≈ AMG._solve(ref, f; maxiter = 3)
    for smoother in (GaussSeidel(), SOR(0.9), AMG.Jacobi(0.6))
        x, xref = zero(f), zero(f)
        smoother(Acsr, x, f)
        smoother(A, xref, f)
        @test x ≈ xref
    end
end

@testset "Multiple right-hand sides" begin
    B = rand(n^2, 2)
    X = AMG._solve(ruge_stuben(csr(Anonsym), Val{2}), B; maxiter = 3)
    ref = ruge_stuben(Anonsym)
    @test X ≈ hcat(AMG._solve(ref, B[:, 1]; maxiter = 3), AMG._solve(ref, B[:, 2]; maxiter = 3))
end

@testset "No coarsening" begin
    Acsr = csr(float.(poisson(8)))
    ml = ruge_stuben(Acsr)
    @test length(ml) == 1
    @test ml.final_A === Acsr
    @test AMG._solve(ml, Acsr * ones(8)) ≈ ones(8)
end

@testset "Int32 indices" begin
    Acsr = csr(SparseMatrixCSC{Float64, Int32}(Asym))
    ml = ruge_stuben(Acsr)
    @test ml.final_A isa SparseMatrixCSR{1, Float64, Int32}
    @test AMG._solve(ml, Asym * ones(n^2)) ≈ ones(n^2)
end

@testset "Solver interfaces" begin
    Acsr = csr(Asym)
    u = ones(n^2)
    @test solve(Acsr, Asym * u, SmoothedAggregationAMG(); reltol = 1e-10) ≈ u
    prob = LinearProblem(Acsr, Asym * u)
    @test solve(prob, KrylovJL_CG(precs = RugeStubenPreconBuilder()); abstol = 1e-12) ≈ u
end

end
