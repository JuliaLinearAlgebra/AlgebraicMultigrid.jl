struct DiagonalWeighting
end
struct LocalWeighting
end

"""
    JacobiProlongation(ω; degree = 1, weighting = LocalWeighting())

Smooth the tentative prolongator with `degree` steps of Jacobi damped by `ω` and `weighting`.
"""
struct JacobiProlongation{T, W}
    ω::T
    degree::Int
    weighting::W
end
JacobiProlongation(ω; degree = 1, weighting = LocalWeighting()) =
    JacobiProlongation(ω, degree, weighting)

function (j::JacobiProlongation)(A, T, S, B, degree = j.degree, weighting = j.weighting)
    D_inv_S = weight(weighting, A, j.ω)
    P = T
    for i = 1:degree
        P = sparse_difference(P, sparse_product(D_inv_S, P))
    end
    P
end

function weight(::DiagonalWeighting, S, ω)
    D_inv = 1 ./ diag(S)
    D_inv_S = scale_rows(S, D_inv)
    (eltype(S)(ω) / approximate_spectral_radius(D_inv_S)) * D_inv_S
    # (ω) * D_inv_S
end

function weight(::LocalWeighting, S, ω)
    #=D = abs.(S) * ones(eltype(S), size(S, 1))
    D_inv = 1 ./ D[find(D)]
    D_inv_S = scale_rows(S, D_inv)
    eltype(S)(ω) * D_inv_S=#
    D = zeros(eltype(S), size(S,1))
    for i = 1:size(S, 1)
        for j in nzrange(S, i)
            D[nzrow(S, i, j)] += abs(nonzeros(S)[j])
        end
    end
    for i = 1:size(D, 1)
        if D[i] != 0
            D[i] = 1/D[i]
        end
    end
    D_inv_S = scale_rows(S, D)
    # eltype(S)(ω) * D_inv_S
    rmul!(D_inv_S, eltype(S)(ω))
end

function scale_rows!(ret, S, v)
    n = size(S, 1)
    for i = 1:n
        for j in nzrange(S, i)
            nonzeros(ret)[j] *= v[nzrow(S, i, j)]
        end
    end
    ret
end
scale_rows(S, v) = scale_rows!(deepcopy(S), S,  v)

"""
    smoothed_aggregation(A; smooth = JacobiProlongation(4/3), petrov_galerkin = false, kwargs...)

Set up a smoothed aggregation hierarchy for `A`.

The restriction is the adjoint of the prolongator. With `petrov_galerkin = true` and a
non-symmetric `A`, it is the adjoint of the tentative prolongator smoothed with `adjoint(A)`
instead. This helps on strongly non-symmetric matrices, where the default can diverge.
`smooth = JacobiProlongation(1.0)` is recommended with it, since `ω = 4/3` can diverge.
A custom `smooth` is then also called with `adjoint(A)` as its matrix.
"""
function smoothed_aggregation(_A::Union{Symmetric, Hermitian}, args...; kwargs...)
    A, symmetry = get_symmetry_and_data(_A)
    return smoothed_aggregation(A, args...; symmetry, kwargs...)
end

function smoothed_aggregation(A::AbstractMatrix, args...; kwargs...)
    return _smoothed_aggregation(setup_matrix(A), args...; kwargs...)
end

function _smoothed_aggregation(A::TA,
                        ::Type{Val{bs}}=Val{1};
                        B = nothing,
                        symmetry = default_symmetry(A),
                        strength = SymmetricStrength(),
                        aggregate = StandardAggregation(),
                        smooth = JacobiProlongation(4.0/3.0),
                        petrov_galerkin = false,
                        presmoother = GaussSeidel(),
                        postsmoother = GaussSeidel(),
                        improve_candidates = GaussSeidel(iter=4),
                        max_levels = 10,
                        max_coarse = 10,
                        diagonal_dominance = false,
                        keep = false,
                        verbose = false,
                        coarse_solver = _default_coarse_solver(A), kwargs...) where {bs,TA}

    @timeit_debug "prologue" begin

    T = eltype(A)
    n = size(A, 1)
    B = isnothing(B) ? ones(T,n) : copy(B)
    @assert size(A, 1) == size(B, 1)

    levels = Vector{Level{TA, TA, transfer_adjoint_type(TA)}}()
    bsr_flag = false
    w = MultiLevelWorkspace(Val{bs}, eltype(A))
    residual!(w, size(A, 1))

    end

    while length(levels) + 1 < max_levels && size(A, 1) > max_coarse
        @timeit_debug "extend_hierarchy!" A, B, bsr_flag, stop_coarsening = extend_hierarchy_sa!(levels, strength, aggregate, smooth, petrov_galerkin,
                                improve_candidates, diagonal_dominance,
                                keep, A, B, presmoother, postsmoother, symmetry, bsr_flag)
        if stop_coarsening
            _log_coarsening_stalled(A, max_coarse, length(levels) + 1)
            break
        end
        coarse_x!(w, size(A, 1))
        coarse_b!(w, size(A, 1))
        residual!(w, size(A, 1))
    end

    @timeit_debug "coarse solver setup" cs = coarse_solver(coarse_solver_matrix(A))
    ml = MultiLevel(levels, A, cs,  presmoother, postsmoother, w)
    _log_hierarchy(ml, verbose)
    return ml
end

function extend_hierarchy_sa!(levels, strength, aggregate, smooth, petrov_galerkin,
                            improve_candidates, diagonal_dominance,
                            keep, A, B, presmoother, postsmoother,
                            symmetry, bsr_flag)

    # Calculate strength of connection matrix
    @timeit_debug "strength" S, _T = strength(by_rows(A, symmetry), bsr_flag)

    # Aggregation operator
    @timeit_debug "aggregation" AggOp = aggregate(S)

    # Cannot coarsen further if no aggregates were formed (e.g. all nodes isolated)
    size(AggOp, 1) == 0 && return A, B, bsr_flag, true

    # Improve candidates
    b = zeros(eltype(A), size(A,1),size(B,2))
    @timeit_debug "improve candidates" improve_candidates(A, B, b, symmetry)
    @timeit_debug "fit candidates" T, B = fit_candidates(AggOp, B)

    @timeit_debug "restriction setup" begin
        P = smooth(A, T, S, B)
        size(P, 2) == 0 && return A, B, true, true
        R = construct_R(symmetry, smooth, A, T, S, B, P, petrov_galerkin)
    end

    @timeit_debug "RAP" RAP = rap(R, A, P)

    @timeit_debug "smoother setup" begin
        pre = setup_smoother(presmoother, A, symmetry)
        post = setup_smoother(postsmoother, A, symmetry)
        push!(levels, Level(A, P, R, pre, post))
    end

    bsr_flag = true

    # RAP is the coarse matrix and B is the coarse null space
    RAP, B, bsr_flag, false
end

# The restriction is `P'`. For a non-symmetric matrix, the Petrov-Galerkin restriction is
# instead the adjoint of the tentative prolongator `T` smoothed with `adjoint(A)`.
construct_R(::HermitianSymmetry, smooth, A, T, S, B, P, petrov_galerkin) = transfer_adjoint(P)
function construct_R(::NoSymmetry, smooth, A, T, S, B, P, petrov_galerkin)
    petrov_galerkin || return transfer_adjoint(P)
    return transfer_adjoint(smooth(adjoint(A), T, S, B))
end

function fit_candidates(AggOp, B::AbstractVector; tol=1e-10)
    A = adjoint(AggOp)
    n_fine, n_coarse = size(A)

    # Squared norm of the candidate on each aggregate, turned into its scaling below
    scales = zeros(promote_type(eltype(A), eltype(B)), n_coarse)
    for s = 1:nslices(A)
        for j in nzrange(A, s)
            val = B[nzrow(A, s, j)]
            scales[nzcol(A, s, j)] += val*val
        end
    end

    R = zeros(eltype(B), n_coarse)
    for i = 1:n_coarse
        norm_i = sqrt(scales[i])
        threshold_i = tol * norm_i
        if norm_i > threshold_i
            scales[i] = 1 / norm_i
            R[i] = norm_i
        else
            scales[i] = zero(norm_i)
            R[i] = 0
        end
    end

    for s = 1:nslices(A)
        for j in nzrange(A, s)
            nonzeros(A)[j] = B[nzrow(A, s, j)]
            nonzeros(A)[j] *= scales[nzcol(A, s, j)]
        end
    end

    A, R
end

function fit_candidates(AggOp, B::AbstractMatrix; tol=1e-10)
    A = by_rows(AggOp)
    n_fine, m = size(B)
    n_agg, n_fine2 = size(AggOp)
    @assert n_fine2 == n_fine
    n_coarse = m * n_agg
    T = eltype(B)
    Qi, Qj, Qv = Int[], Int[], T[]
    R = zeros(T, n_coarse, m)

    for agg in 1:n_agg
        rows = [nzindex(A, j) for j in nzrange(A, agg)]
        M = @view B[rows, :]     # size(rows) × m

        # TODO the code below can be optimized
        F = qr(M)
        r = min(length(rows), m)
        Qfull = Matrix(F.Q)
        Qagg = Qfull[:, 1:r]
        Rj = F.R

        offset = (agg - 1) * m

        for local_i in 1:length(rows), local_j in 1:r
            val = Qagg[local_i, local_j]
            if abs(val) >= tol && !iszero(val)
                push!(Qi, rows[local_i])
                push!(Qj, offset+local_j)
                push!(Qv, val)
            end
        end

        R[offset+1:offset+r, :] .= Rj[1:r, :]
    end

    return sparse_like(A, Qi, Qj, Qv, n_fine, n_coarse), R
end
