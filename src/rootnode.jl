function (ep::EnergyProlongation)(A, S, AggOp, roots, B, m)
    rootdofs = [(r - 1) * m + c for r in roots for c in 1:m]
    isroot = falses(size(A, 1))
    isroot[rootdofs] .= true
    Bc = B[rootdofs, :]

    Nt = sparsity_pattern(S, AggOp, roots, m, ep.degree, ep.prefilter)
    Pt = tentative_prolongator(Nt, AggOp, B, Bc, isroot, m, eltype(A))
    return smooth_prolongator(ep, Pt, A, B, Bc, isroot), Bc
end

function root_node_pattern!(Nt, roots, m)
    for (aggregate, root) in enumerate(roots), c in 1:m
        for idx in nzrange(Nt, (root - 1) * m + c)
            Nt.nzval[idx] = Nt.rowval[idx] == (aggregate - 1) * m + c
        end
    end
    dropzeros!(Nt)
end

# Transposed sparsity pattern `S^degree * AggOp'` with identity rows at the root nodes.
function sparsity_pattern(S, AggOp, roots, m, degree, prefilter)
    St = normalize_strength(S)
    Nt = copy(AggOp)
    for _ in 1:degree
        Nt = Nt * St
    end
    root_node_pattern!(Nt, roots, 1)
    isnothing(prefilter) || filter_rows!(Nt, prefilter)
    m == 1 && return Nt
    root_node_pattern!(kron(Nt, ones(m, m)), roots, m)
end

# Transposed prolongator on the pattern `Nt` which interpolates the first `m` candidates
# over each aggregate and is the identity at the root nodes.
function tentative_prolongator(Nt, AggOp, B, Bc, isroot, m, ::Type{Tv}) where {Tv}
    Pt = SparseMatrixCSC(size(Nt)..., Nt.colptr, Nt.rowval, zeros(Tv, nnz(Nt)))
    candidates = 1:min(m, size(B, 2))
    X = [pinv(Bc[(aggregate - 1) * m .+ (1:m), candidates]) for aggregate in axes(AggOp, 1)]
    for node in axes(AggOp, 2), aggregate in view(AggOp.rowval, nzrange(AggOp, node))
        for i in (node - 1) * m .+ (1:m), idx in nzrange(Pt, i)
            j = Pt.rowval[idx]
            if isroot[i]
                Pt.nzval[idx] = 1
            elseif (j - 1) ÷ m + 1 == aggregate
                Pt.nzval[idx] = transpose(view(B, i, candidates)) * view(X[aggregate], :, (j - 1) % m + 1)
            end
        end
    end
    Pt
end

"""
    root_node_amg(A, [Val{bs}]; kwargs...)

Root-node AMG hierarchy following Manteuffel, Olson, Schroder & Southworth,
"A root-node based algebraic multigrid method", SIAM J. Sci. Comput. 39(5), 2017.

Keyword arguments:
* `B`: near null space candidates as columns, defaults to the constant vector.
* `dofs_per_node`: number of unknowns per node of a vector problem. The unknowns of each
  node must be numbered consecutively.
* `smooth`: prolongation smoother, see [`EnergyProlongation`](@ref).
* `symmetry`, `strength`, `aggregate`, `presmoother`, `postsmoother`, `improve_candidates`,
  `max_levels`, `max_coarse`, `verbose`, `coarse_solver`: as for `smoothed_aggregation`.
"""
function root_node_amg(_A::Union{Symmetric, Hermitian}, args...; kwargs...)
    A, symmetry = get_symmetry_and_data(_A)
    return root_node_amg(A, args...; symmetry, kwargs...)
end

function root_node_amg(A::TA,
                    ::Type{Val{bs}}=Val{1};
                    B = nothing,
                    dofs_per_node = 1,
                    symmetry = default_symmetry(A),
                    strength = SymmetricStrength(),
                    aggregate = StandardAggregation(),
                    smooth = EnergyProlongation(),
                    presmoother = GaussSeidel(),
                    postsmoother = GaussSeidel(),
                    improve_candidates = GaussSeidel(iter=4),
                    max_levels = 10,
                    max_coarse = 10,
                    verbose = false,
                    coarse_solver = _default_coarse_solver(A), kwargs...) where {T,V,bs,TA<:SparseMatrixCSC{T,V}}

    n = size(A, 1)
    @assert n % dofs_per_node == 0
    B = isnothing(B) ? ones(T, n, 1) : reshape(copy(B), n, :)

    levels = Vector{Level{TA, TA, Adjoint{T, TA}}}()
    bsr_flag = false
    w = MultiLevelWorkspace(Val{bs}, eltype(A))
    residual!(w, size(A, 1))

    while length(levels) + 1 < max_levels && size(A, 1) > max_coarse
        A, B, bsr_flag, stop_coarsening = extend_hierarchy_rn!(levels, strength, aggregate, smooth,
                                improve_candidates, A, B, dofs_per_node,
                                presmoother, postsmoother, symmetry, bsr_flag)
        if stop_coarsening
            _log_coarsening_stalled(A, max_coarse, length(levels) + 1)
            break
        end
        coarse_x!(w, size(A, 1))
        coarse_b!(w, size(A, 1))
        residual!(w, size(A, 1))
    end

    cs = coarse_solver(A)
    ml = MultiLevel(levels, A, cs, presmoother, postsmoother, w)
    _log_hierarchy(ml, verbose)
    return ml
end

function extend_hierarchy_rn!(levels, strength, aggregate, smooth,
                              improve_candidates, A, B, dofs_per_node,
                              presmoother, postsmoother, symmetry, bsr_flag)
    if symmetry isa HermitianSymmetry
        S, _ = strength(A, bsr_flag)
    else
        S, _ = strength(adjoint(A), bsr_flag)
    end
    dofs_per_node == 1 || (S = amalgamate(S, dofs_per_node))
    AggOp, roots = aggregate_with_roots(aggregate, S)
    size(AggOp, 1) == 0 && return A, B, bsr_flag, true

    improve_candidates(A, B, zeros(eltype(B), size(B)), symmetry)

    P, Bc = smooth(A, S, AggOp, roots, B, dofs_per_node)
    R = construct_R(symmetry, P)
    RAP = R * A * P

    pre = setup_smoother(presmoother, A, symmetry)
    post = setup_smoother(postsmoother, A, symmetry)
    push!(levels, Level(A, P, R, pre, post))

    RAP, Bc, true, false
end
