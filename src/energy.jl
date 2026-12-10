"""
    RowFilter(; θ = 0.0, k = typemax(Int))

Keep the `k` largest entries of each row and drop the entries smaller than `θ` times the largest one.
"""
struct RowFilter
    θ::Float64
    k::Int
end
RowFilter(; θ = 0.0, k = typemax(Int)) = RowFilter(θ, k)

# Rows are stored as the columns of the transposed matrix `Gt`.
function filter_rows!(Gt::SparseMatrixCSC, f::RowFilter)
    vals = nonzeros(Gt)
    for i in axes(Gt, 2)
        rng = nzrange(Gt, i)
        isempty(rng) && continue
        threshold = f.θ * maximum(abs, view(vals, rng))
        if f.k < length(rng)
            threshold = max(threshold, partialsort!(abs.(view(vals, rng)), f.k, rev = true))
        end
        for idx in rng
            abs(vals[idx]) < threshold && (vals[idx] = 0)
        end
    end
    dropzeros!(Gt)
end

"""
    EnergyProlongation(; degree = 1, maxiter = ceil(Int, 3degree / 2), tol = 1e-8,
                       weighting = LocalWeighting(), prefilter = nothing, postfilter = nothing)

Prolongation smoother minimizing the energy of the prolongator subject to the exact
interpolation of the near null space, for `smoothed_aggregation` and `root_node_amg`.
The sparsity pattern reaches `degree` strong connections beyond the tentative prolongator
and can be reduced with a `RowFilter` before (`prefilter`) and after (`postfilter`) the
`maxiter` conjugate gradient iterations, which are preconditioned with `weighting` and
stopped at the relative tolerance `tol`.
"""
struct EnergyProlongation{W, F1, F2}
    degree::Int
    maxiter::Int
    tol::Float64
    weighting::W
    prefilter::F1
    postfilter::F2
end
function EnergyProlongation(; degree = 1, maxiter = ceil(Int, 3degree / 2), tol = 1e-8,
        weighting = LocalWeighting(), prefilter = nothing, postfilter = nothing)
    EnergyProlongation(degree, maxiter, tol, weighting, prefilter, postfilter)
end

function (ep::EnergyProlongation)(A, T, S, B)
    Tt = sparse(transpose(T))
    Nt = abs.(Tt)
    St = normalize_strength(S)
    for _ in 1:ep.degree
        Nt = Nt * St
    end
    isnothing(ep.prefilter) || filter_rows!(Nt, ep.prefilter)
    Pt = SparseMatrixCSC(size(Nt)..., Nt.colptr, Nt.rowval, zeros(eltype(A), nnz(Nt)))
    copy_on_pattern!(Pt, Tt)
    smooth_prolongator(ep, Pt, A, T * B, B, falses(size(A, 1)))
end

# Energy minimization for the transposed tentative prolongator `Pt` with explicit zeros on
# its sparsity pattern. The rows flagged in `isroot` are kept.
function smooth_prolongator(ep::EnergyProlongation, Pt, A, B, Bc, isroot)
    At = sparse(transpose(A))
    weights = energy_weights(ep.weighting, At)
    minimize_energy!(Pt, At, B, Bc, isroot, weights, ep.maxiter, ep.tol)
    if !isnothing(ep.postfilter)
        filter_rows!(Pt, ep.postfilter)
        minimize_energy!(Pt, At, B, Bc, isroot, weights, 1, ep.tol)
    end
    dropzeros!(convert(typeof(A), sparse(transpose(Pt))))
end

energy_weights(::LocalWeighting, At) = [sum(abs, view(nonzeros(At), nzrange(At, i))) for i in axes(At, 2)]
energy_weights(::DiagonalWeighting, At) = abs.(diag(At))

# Column `i` of `S` holds the strength of the connections of row `i`. Scale them to a unit
# diagonal and a unit largest off-diagonal entry.
function normalize_strength(S)
    St = remove_diag!(copy(S))
    scale_cols_by_largest_entry!(St)
    St + I
end

function copy_on_pattern!(Pt, Tt)
    for i in axes(Pt, 2)
        rng = nzrange(Pt, i)
        idx = first(rng)
        for k in nzrange(Tt, i)
            while idx <= last(rng) && Pt.rowval[idx] < Tt.rowval[k]
                idx += 1
            end
            idx <= last(rng) && Pt.rowval[idx] == Tt.rowval[k] && (Pt.nzval[idx] = Tt.nzval[k])
        end
    end
    Pt
end

# Pseudoinverses of the coarse candidates restricted to the pattern of each non-root row.
function constraint_pinv(Pt, Bc, isroot)
    G = zeros(eltype(Pt), size(Bc, 2), nnz(Pt))
    rtol = sqrt(eps(real(eltype(Pt))))
    for i in axes(Pt, 2)
        rng = nzrange(Pt, i)
        (isroot[i] || isempty(rng)) && continue
        rows = view(Pt.rowval, rng)
        G[:, rng] = size(Bc, 2) == 1 ? pinv(view(Bc, rows, 1)) : pinv(Bc[rows, :]; rtol)
    end
    G
end

# Minimal norm update of the non-root rows of `x` such that `x * Bc == Bf`, see (12) in
# Manteuffel et al. (2017). `Bf = nothing` projects onto `x * Bc == 0`.
function enforce_constraints!(x, Pt, G, Bc, isroot, Bf = nothing)
    defect = zeros(eltype(x), size(Bc, 2))
    for i in axes(Pt, 2)
        isroot[i] && continue
        rng = nzrange(Pt, i)
        for c in eachindex(defect)
            defect[c] = isnothing(Bf) ? 0 : Bf[i, c]
            for idx in rng
                defect[c] -= x[idx] * Bc[Pt.rowval[idx], c]
            end
        end
        for idx in rng, c in eachindex(defect)
            x[idx] += defect[c] * G[c, idx]
        end
    end
    x
end

# `y = A * x` restricted to the non-root rows of the pattern of `Pt`, with `At = transpose(A)`.
function pattern_mul!(y, At, x, Pt, isroot, position)
    fill!(y, 0)
    for i in axes(Pt, 2)
        isroot[i] && continue
        rng = nzrange(Pt, i)
        for idx in rng
            position[Pt.rowval[idx]] = idx
        end
        for k in nzrange(At, i)
            a = At.nzval[k]
            for idx in nzrange(Pt, At.rowval[k])
                p = position[Pt.rowval[idx]]
                p == 0 || (y[p] += a * x[idx])
            end
        end
        for idx in rng
            position[Pt.rowval[idx]] = 0
        end
    end
    y
end

# Preconditioned conjugate gradients for the energy of the columns of the prolongator on its
# sparsity pattern, subject to `P * Bc == B` and the identity at the root nodes.
function minimize_energy!(Pt, At, B, Bc, isroot, weights, maxiter, tol)
    G = constraint_pinv(Pt, Bc, isroot)
    p = nonzeros(Pt)
    enforce_constraints!(p, Pt, G, Bc, isroot, B)

    position = zeros(Int, size(Pt, 1))
    r = pattern_mul!(similar(p), At, p, Pt, isroot, position)
    enforce_constraints!(rmul!(r, -1), Pt, G, Bc, isroot)
    z, d, Ad = similar(p), zero(p), similar(p)
    rz_initial = rz_old = one(real(eltype(p)))
    for iter in 1:maxiter
        for i in axes(Pt, 2), idx in nzrange(Pt, i)
            z[idx] = iszero(weights[i]) ? weights[i] : r[idx] / weights[i]
        end
        rz = real(dot(r, z))
        iter == 1 && (rz_initial = rz)
        rz <= tol^2 * rz_initial && break
        d .= z .+ (rz / rz_old) .* d
        rz_old = rz
        pattern_mul!(Ad, At, d, Pt, isroot, position)
        enforce_constraints!(Ad, Pt, G, Bc, isroot)
        dAd = real(dot(d, Ad))
        dAd > 0 || break
        p .+= (rz / dAd) .* d
        r .-= (rz / dAd) .* Ad
    end
    Pt
end
