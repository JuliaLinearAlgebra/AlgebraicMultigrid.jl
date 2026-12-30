@testset "Complex-valued problems" begin
    A = poisson((5, 5))
    Ac = A .* 1/√2 + A .* im/√2

    Random.seed!(1337)
    u = rand(Complex{Float64}, 5*5)
    b = Ac*u

    rs = ruge_stuben(Ac)
    usolrs = AlgebraicMultigrid._solve(rs, b)

    @test usolrs ≈ u

    @test_throws ErrorException smoothed_aggregation(Ac)

    # Hermitian with complex entries: unitary diagonal scaling of the Poisson matrix
    D = spdiagm(cis.(1:25))
    Ah = D' * poisson(ComplexF64, (5, 5)) * D
    @test ishermitian(Ah) && !issymmetric(Ah)
    bh = Ah * u

    @testset "$smoother" for smoother in (GaussSeidel(), SOR(0.9), AlgebraicMultigrid.Jacobi(0.6))
        x, xref = zero(bh), zero(bh)
        smoother(Ah, x, bh)
        smoother(Ah, xref, bh, AlgebraicMultigrid.NoSymmetry())
        @test x ≈ xref
    end

    @test AlgebraicMultigrid._solve(ruge_stuben(Ah), bh; reltol = 1e-10) ≈ u
end
