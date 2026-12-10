struct Level{TA, TP, TR}
    A::TA
    P::TP
    R::TR
    # Making these concrete triggers https://github.com/JuliaLang/julia/issues/61839
    presmoother #::TPre
    postsmoother #::TPost
end

function Base.show(io::IO, l::Level)
    print(io, "Level with R $(size(l.R)) | A $(size(l.A)) | P $(size(l.P))")
end

struct MultiLevel{S, Pre, Post, TA, TP, TR, TW}
    levels::Vector{Level{TA, TP, TR}}
    final_A::TA
    coarse_solver::S
    presmoother::Pre   # Deprecated. Use the level's smoother.
    postsmoother::Post # Deprecated. Use the level's smoother.
    workspace::TW
end

struct MultiLevelWorkspace{TX, bs}
    coarse_xs::Vector{TX}
    coarse_bs::Vector{TX}
    res_vecs::Vector{TX}
end
function MultiLevelWorkspace(::Type{Val{bs}}, ::Type{T}) where {bs, T<:Number}
    if bs === 1
        TX = Vector{T}
    else
        TX = Matrix{T}
    end
    MultiLevelWorkspace{TX, bs}(TX[], TX[], TX[])
end
Base.eltype(w::MultiLevelWorkspace{TX}) where TX = eltype(TX)
blocksize(w::MultiLevelWorkspace{TX, bs}) where {TX, bs} = bs

function residual!(m::MultiLevelWorkspace{TX, bs}, n) where {TX, bs}
    if bs === 1
        push!(m.res_vecs, TX(undef, n))
    else
        push!(m.res_vecs, TX(undef, n, bs))
    end
end
function coarse_x!(m::MultiLevelWorkspace{TX, bs}, n) where {TX, bs}
    if bs === 1
        push!(m.coarse_xs, TX(undef, n))
    else
        push!(m.coarse_xs, TX(undef, n, bs))
    end
end
function coarse_b!(m::MultiLevelWorkspace{TX, bs}, n) where {TX, bs}
    if bs === 1
        push!(m.coarse_bs, TX(undef, n))
    else
        push!(m.coarse_bs, TX(undef, n, bs))
    end
end

Base.length(ml::MultiLevel) = length(ml.levels) + 1

function Base.show(io::IO, ml::MultiLevel)
    op = operator_complexity(ml)
    g = grid_complexity(ml)
    c = ml.coarse_solver
    total_nnz = nnz(ml.final_A)
    if !isempty(ml.levels)
        total_nnz += sum(nnz(level.A) for level in ml.levels)
    end
    lstr = ""
    if !isempty(ml.levels)
    for (i, level) in enumerate(ml.levels)
        lstr = lstr *
            @sprintf "   %2d   %10d   %10d [%5.2f%%]\n" i size(level.A, 1) nnz(level.A) (100 * nnz(level.A) / total_nnz)
    end
    end
    lstr = lstr *
        @sprintf "   %2d   %10d   %10d [%5.2f%%]" length(ml.levels) + 1 size(ml.final_A, 1) nnz(ml.final_A) (100 * nnz(ml.final_A) / total_nnz)

    opround = round(op, digits = 3)
    ground = round(g, digits = 3)

    str = """
    Multilevel Solver
    -----------------
    Operator Complexity: $opround
    Grid Complexity: $ground
    No. of Levels: $(length(ml))
    Coarse Solver: $c
    Level     Unknowns     NonZeros
    -----     --------     --------
    $lstr
    """
    print(io, str)
end

function operator_complexity(ml::MultiLevel)
    if !isempty(ml.levels)
        (sum(nnz(level.A) for level in ml.levels) +
                nnz(ml.final_A)) / nnz(ml.levels[1].A)
    else
        1.
    end
end

function grid_complexity(ml::MultiLevel)
    if !isempty(ml.levels)
        (sum(size(level.A, 1) for level in ml.levels) +
                size(ml.final_A, 1)) / size(ml.levels[1].A, 1)
    else
        1.
    end
end

# A coarsening step produced no coarse unknowns. At level 1 there is no hierarchy
# at all (warn once); deeper, it only leaves a larger coarsest level (debug).
function _log_coarsening_stalled(A, max_coarse, level)
    if level == 1
        @warn "Could not coarsen the input matrix; the coarse solver will be applied to the full matrix. This usually means no strong connections were found; consider lowering the strength-of-connection threshold." unknowns = size(A, 1) max_coarse maxlog = 1
    else
        @debug "Coarsening stalled before reaching max_coarse; the coarse solver will be applied to this level directly." level unknowns = size(A, 1) max_coarse
    end
end

# Debug messages are shown with `ENV["JULIA_DEBUG"] = "AlgebraicMultigrid"`.
function _log_hierarchy(ml::MultiLevel, verbose::Bool)
    if verbose
        @info string(ml)
    else
        @debug string(ml)
    end
end

_print_residual(itr, normres) =
    @printf "Norm of residual at iteration %6d is %.4e\n" itr normres

function _residual_norm!(res, A, x, b)
    mul!(res, A, x)
    residual!(res, b)
    return norm(res)
end

abstract type Cycle end
struct V <: Cycle
end

struct W <: Cycle
end

struct F <: Cycle
end

"""
    _solve(ml::MultiLevel, b::AbstractArray, cycle, kwargs...)

Execute multigrid cycling.

Arguments
=========
* ml::MultiLevel - the multigrid hierarchy
* b::Vector - the right hand side
* cycle -  multigird cycle to execute at each iteration. Defaults to AMG.V()

Keyword Arguments
=================
* reltol::Float64 - relative tolerance criteria for convergence, the absolute tolerance will be `reltol * norm(b)`
* abstol::Float64 - absolute tolerance criteria for convergence
* maxiter::Int64 - maximum number of iterations to execute
* verbose::Bool - print the residual norm of the initial guess (iteration 0) and after each iteration
* log::Bool - return vector of residuals along with solution
* B::AbstractArray - the **near null space** in SA-AMG, which represents the low energy that cannot be attenuated by relaxtion, and thus needs to be perserved across the coarse grid. 

!!! note
    `B` can be:
        - a `Vector` (e.g., for scalar PDEs),
        - a `Matrix` (e.g., for vector PDEs or systems with multiple equations),
    If `B` is not provided, it defaults to a vector of ones.
"""
function _solve(ml::MultiLevel, b::AbstractArray, args...; kwargs...)
    n = length(ml) == 1 ? size(ml.final_A, 1) : size(ml.levels[1].A, 1)
    V = promote_type(eltype(ml.workspace), eltype(b))
    x = zeros(V, size(b))
    return _solve!(x, ml, b, args...; kwargs...)
end
# With `log` constant, aggressive constprop infers `x` or `(x, residuals)`, not a Union.
Base.@constprop :aggressive function _solve!(x, ml::MultiLevel, b::AbstractArray{T},
                                    cycle::Cycle = V();
                                    maxiter::Int = 100,
                                    abstol::Real = zero(real(eltype(b))),
                                    reltol::Real = sqrt(eps(real(eltype(b)))),
                                    verbose::Bool = false,
                                    log::Bool = false,
                                    calculate_residual = true, kwargs...) where {T}

    A = length(ml) == 1 ? ml.final_A : ml.levels[1].A
    V = promote_type(eltype(A), eltype(b))
    log && (residuals = Vector{V}())
    normres = normb = norm(b)
    if normb != 0
        abstol = max(reltol * normb, abstol)
    end

    res = ml.workspace.res_vecs[1]
    calculate_residual && (normres = _residual_norm!(res, A, x, b))
    log && push!(residuals, normres)
    verbose && calculate_residual && _print_residual(0, normres)
    itr = lvl = 1
    while itr <= maxiter && (!calculate_residual || normres > abstol)
        if length(ml) == 1
            @timeit_debug "Coarse solve" ml.coarse_solver(x, b)
        else
            __solve!(x, ml, cycle, b, lvl)
        end
        if calculate_residual
            normres = _residual_norm!(res, A, x, b)
            log && push!(residuals, normres)
            verbose && _print_residual(itr, normres)
        end
        itr += 1
    end

    # @show residuals
    log ? (x, residuals) : x
end

# res .= b .- res, with `res` (a workspace vector) shaped like `b`. The
# reshape is bound once: written as `reshape(res, size(b)) .= b .-
# reshape(res, size(b))`, the two wrappers are distinct objects over the same
# memory, so broadcast copies the source to unalias it, allocating a vector
# of the level's size on every level of every cycle. When both are vectors
# no reshape is needed at all, and skipping it saves the wrapper `reshape`
# allocates on every level of every cycle.
residual!(res::AbstractVector, b::AbstractVector) = (res .= b .- res; res)
function residual!(res, b)
    r = reshape(res, size(b))
    r .= b .- r
    return res
end

function __solve_next!(x, ml, cycle::V, b, lvl)
    __solve!(x, ml, cycle, b, lvl)
end

function __solve_next!(x, ml, cycle::W, b, lvl)
    __solve!(x, ml, cycle, b, lvl)
    __solve!(x, ml, cycle, b, lvl)
end

function __solve_next!(x, ml, cycle::F, b, lvl)
    __solve!(x, ml, cycle, b, lvl)
    __solve!(x, ml, V(), b, lvl)
end

function __solve!(x, ml, cycle::Cycle, b, lvl)
    A = ml.levels[lvl].A
    @timeit_debug "Presmoother" smooth!(x, ml.levels[lvl].presmoother, b)

    res = ml.workspace.res_vecs[lvl]
    @timeit_debug "Residual eval" mul!(res, A, x)
    residual!(res, b)

    coarse_b = ml.workspace.coarse_bs[lvl]
    @timeit_debug "Restriction" mul!(coarse_b, ml.levels[lvl].R, res)

    coarse_x = ml.workspace.coarse_xs[lvl]
    coarse_x .= 0
    if lvl == length(ml.levels)
        @timeit_debug "Coarse solve" ml.coarse_solver(coarse_x, coarse_b)
    else
        coarse_x = __solve_next!(coarse_x, ml, cycle, coarse_b, lvl + 1)
    end

    @timeit_debug "Prolongation" mul!(res, ml.levels[lvl].P, coarse_x)
    x .+= res

    @timeit_debug "Postsmoother" smooth!(x, ml.levels[lvl].postsmoother, b)

    x
end

### CommonSolve.jl spec
struct AMGSolver{T, ML <: MultiLevel}
    ml::ML
    b::Vector{T}
end
AMGSolver{T}(ml::ML, b) where {T, ML <: MultiLevel} = AMGSolver{T, ML}(ml, b)

abstract type AMGAlg end

struct RugeStubenAMG  <: AMGAlg end
struct SmoothedAggregationAMG  <: AMGAlg end
struct RootNodeAMG  <: AMGAlg end

function solve(A::AbstractMatrix, b::Vector, s::AMGAlg, args...; kwargs...)
    solt = init(s, A, b, args...; kwargs...)
    solve!(solt, args...; kwargs...)
end
function init(::RugeStubenAMG, A, b, args...; kwargs...)
    AMGSolver(ruge_stuben(A; kwargs...), b)
end
function init(sa::SmoothedAggregationAMG, A, b; kwargs...)
    AMGSolver(smoothed_aggregation(A; kwargs...), b)
end
function init(::RootNodeAMG, A, b; kwargs...)
    AMGSolver(root_node_amg(A; kwargs...), b)
end
function solve!(solt::AMGSolver, args...; kwargs...) 
    _solve(solt.ml, solt.b, args...; kwargs...)   
end
