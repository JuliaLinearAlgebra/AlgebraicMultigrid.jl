using SparseArrays, LinearAlgebra

energy(A, P) = tr(Matrix(P' * A * P))

# Q1 plane strain stiffness on an nx × ny grid of unit squares, clamped at x = 0.
function elasticity_2d(nx, ny; E = 1.0, ν = 0.3)
    D = E / ((1 + ν) * (1 - 2ν)) * [1-ν ν 0; ν 1-ν 0; 0 0 (1-2ν)/2]
    Ke = zeros(8, 8)
    for ξ in (-1, 1) ./ sqrt(3), η in (-1, 1) ./ sqrt(3)
        dN = [-(1 - η) (1 - η) (1 + η) -(1 + η); -(1 - ξ) -(1 + ξ) (1 + ξ) (1 - ξ)] ./ 2
        Bm = zeros(3, 8)
        for a in 1:4
            Bm[1, 2a-1] = Bm[3, 2a] = dN[1, a]
            Bm[2, 2a] = Bm[3, 2a-1] = dN[2, a]
        end
        Ke += Bm' * D * Bm ./ 4
    end
    node(i, j) = (j - 1) * (nx + 1) + i
    I, J, V = Int[], Int[], Float64[]
    for j in 1:ny, i in 1:nx
        nodes = (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
        dofs = [2n - 2 + c for n in nodes for c in 1:2]
        for a in 1:8, b in 1:8
            push!(I, dofs[a]); push!(J, dofs[b]); push!(V, Ke[a, b])
        end
    end
    K = sparse(I, J, V)
    free = [2node(i, j) - 2 + c for j in 1:ny+1 for i in 2:nx+1 for c in 1:2]
    B = zeros(2 * (nx + 1) * (ny + 1), 3)
    for j in 1:ny+1, i in 1:nx+1
        n = node(i, j)
        B[2n-1, :] .= (1, 0, -(j - 1))
        B[2n, :] .= (0, 1, i - 1)
    end
    return K[free, free], B[free, :]
end

# Q1 stiffness on an nx × ny × nz grid of unit cubes, clamped at x = 0.
function elasticity_3d(nx, ny, nz; E = 1.0, ν = 0.3)
    λ, μ = E * ν / ((1 + ν) * (1 - 2ν)), E / (2 * (1 + ν))
    D = [λ+2μ λ λ 0 0 0; λ λ+2μ λ 0 0 0; λ λ λ+2μ 0 0 0; 0 0 0 μ 0 0; 0 0 0 0 μ 0; 0 0 0 0 0 μ]
    corners = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    Ke = zeros(24, 24)
    gauss = (-1, 1) ./ sqrt(3)
    for ξ in gauss, η in gauss, ζ in gauss
        Bm = zeros(6, 24)
        for (a, (ξa, ηa, ζa)) in enumerate(corners)
            dx = ξa * (1 + ηa * η) * (1 + ζa * ζ) / 4
            dy = ηa * (1 + ξa * ξ) * (1 + ζa * ζ) / 4
            dz = ζa * (1 + ξa * ξ) * (1 + ηa * η) / 4
            Bm[1, 3a-2] = Bm[5, 3a] = Bm[6, 3a-1] = dx
            Bm[2, 3a-1] = Bm[4, 3a] = Bm[6, 3a-2] = dy
            Bm[3, 3a] = Bm[4, 3a-1] = Bm[5, 3a-2] = dz
        end
        Ke += Bm' * D * Bm ./ 8
    end
    node(i, j, l) = ((l - 1) * (ny + 1) + (j - 1)) * (nx + 1) + i
    I, J, V = Int[], Int[], Float64[]
    for l in 1:nz, j in 1:ny, i in 1:nx
        nodes = [node(i + (c[1] + 1) ÷ 2, j + (c[2] + 1) ÷ 2, l + (c[3] + 1) ÷ 2) for c in corners]
        dofs = [3n - 3 + c for n in nodes for c in 1:3]
        for a in 1:24, b in 1:24
            push!(I, dofs[a]); push!(J, dofs[b]); push!(V, Ke[a, b])
        end
    end
    K = sparse(I, J, V)
    B = zeros(size(K, 1), 6)
    free = Int[]
    for l in 1:nz+1, j in 1:ny+1, i in 1:nx+1
        n = node(i, j, l)
        x, y, z = i - 1, j - 1, l - 1
        B[3n-2, :] .= (1, 0, 0, 0, z, -y)
        B[3n-1, :] .= (0, 1, 0, -z, 0, x)
        B[3n, :] .= (0, 0, 1, y, -x, 0)
        i > 1 && append!(free, 3n-2:3n)
    end
    return K[free, free], B[free, :]
end
