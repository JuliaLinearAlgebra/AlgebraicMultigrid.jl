function ruge_stuben(_A::Union{Symmetric, Hermitian}, args...; kwargs...)
    A, symmetry = get_symmetry_and_data(_A)
    return ruge_stuben(A, args...; symmetry, kwargs...)
end

function ruge_stuben(A::AbstractMatrix, args...; kwargs...)
    return _ruge_stuben(setup_matrix(A), args...; kwargs...)
end

function _ruge_stuben(A::TA,
                ::Type{Val{bs}}=Val{1};
                strength = Classical(0.25),
                symmetry = default_symmetry(A),
                CF = RS(),
                presmoother = GaussSeidel(),
                postsmoother = GaussSeidel(),
                max_levels = 10,
                max_coarse = 10,
                verbose = false,
                coarse_solver = _default_coarse_solver(A), kwargs...) where {bs,TA}

    # fails if near null space `B` is provided
    haskey(kwargs, :B) && kwargs[:B] !== nothing && error("near null space `B` is only supported for smoothed aggregation AMG, not Ruge-Stüben AMG.")

    levels = Vector{Level{TA, transfer_adjoint_type(TA), TA}}()
    w = MultiLevelWorkspace(Val{bs}, eltype(A))
    residual!(w, size(A, 1))

    while length(levels) + 1 < max_levels && size(A, 1) > max_coarse
        @timeit_debug "extend_hierarchy!" A, stop_coarsening = extend_hierarchy_rs!(levels, strength, CF, A, presmoother, postsmoother, symmetry)
        if stop_coarsening
            _log_coarsening_stalled(A, max_coarse, length(levels) + 1)
            break
        end
        coarse_x!(w, size(A, 1))
        coarse_b!(w, size(A, 1))
        residual!(w, size(A, 1))
    end

    @timeit_debug "coarse solver setup" cs = coarse_solver(coarse_solver_matrix(A))
    ml = MultiLevel(levels, A, cs, presmoother, postsmoother, w)
    _log_hierarchy(ml, verbose)
    return ml
end

function extend_hierarchy_rs!(levels, strength, CF, A, presmoother, postsmoother, symmetry)
    At = by_rows(A, symmetry)
    @timeit_debug "strength" S, T = strength(At)
    @timeit_debug "splitting" splitting = CF(S)
    @timeit_debug "interpolation" P, R = direct_interpolation(At, T, splitting)
    size(P, 2) == 0 && return A, true
    @timeit_debug "RAP" RAP = rap(R, A, P)

    @timeit_debug "smoother setup" begin
        pre = setup_smoother(presmoother, A, symmetry)
        post = setup_smoother(postsmoother, A, symmetry)
        push!(levels, Level(A, P, R, pre, post))
    end

    return RAP, false
end

# Entries of `At` on the sparsity pattern of `T`, which is part of the pattern of `At`.
function restrict_to_pattern(At, T)
    vals = zeros(eltype(At), length(nonzeros(T)))
    for i = 1:nslices(T)
        k = first(nzrange(At, i))
        for j in nzrange(T, i)
            while nzindex(At, k) != nzindex(T, j)
                k += 1
            end
            vals[j] = nonzeros(At)[k]
        end
    end
    with_nonzeros(T, vals)
end

function direct_interpolation(At, T, splitting)
    T = restrict_to_pattern(At, T)

    @timeit_debug "di pass1" Pp = rs_direct_interpolation_pass1(T, splitting)
    @timeit_debug "di pass2" Px, Pj, Pp = rs_direct_interpolation_pass2(At, T, splitting, Pp)
    # The compressed slices of `X` are the rows of the prolongation
    X = compressed(At, size(At, 1), isempty(Pj) ?  0 : maximum(Pj), Pp, Pj, Px)
    return isrowmajor(X) ? (X, transfer_adjoint(X)) : (transfer_adjoint(X), X)
end

# calculates the number of nonzeros in each column of the interpolation matrix
function rs_direct_interpolation_pass1(T::AbstractSparseMatrix{Tv,Ti}, splitting) where {Tv,Ti}
    n = size(T, 2)
    Bp = ones(Ti, n+1)
    nnzplus1 = 1
    for i = 1:n
        if splitting[i] == C_NODE
            nnzplus1 += 1
        else
            for j in nzrange(T, i)
                row = nzindex(T, j)
                if splitting[row] == C_NODE
                    nnzplus1 += 1
                end
            end
        end
        Bp[i+1] = nnzplus1
    end
    Bp
 end


function rs_direct_interpolation_pass2(At::AbstractSparseMatrix{Tv,Ti},
                                                T::AbstractSparseMatrix{Tv, Ti},
                                                splitting,
                                                Bp::Vector{Ti}) where {Tv,Ti}
                                                
    Bx = zeros(Tv, Bp[end] - 1)
    Bj = zeros(Ti, Bp[end] - 1)

    n = size(At, 1)

    for i = 1:n
        if splitting[i] == C_NODE
            Bj[Bp[i]] = i
            Bx[Bp[i]] = 1
        else
            sum_strong_pos = zero(Tv)
            sum_strong_neg = zero(Tv)
            for j in nzrange(T, i)
                row = nzindex(T, j)
                sval = nonzeros(T)[j]
                if splitting[row] == C_NODE
                    if real(sval) < 0
                        sum_strong_neg += sval
                    else
                        sum_strong_pos += sval
                    end
                end
            end
            sum_all_pos = zero(Tv)
            sum_all_neg = zero(Tv)
            diag = zero(Tv)
            for j in nzrange(At, i)
                row = nzindex(At, j)
                aval = nonzeros(At)[j]
                if row == i
                    diag += aval
                else
                    if real(aval) < 0
                        sum_all_neg += aval
                    else
                        sum_all_pos += aval
                    end
                end
            end

            if sum_strong_pos == 0
                beta = zero(diag)
                if real(diag) >= 0
                    diag += sum_all_pos
                end
            else
                beta = sum_all_pos / sum_strong_pos
            end

            if sum_strong_neg == 0
                alpha = zero(diag)
                if real(diag) < 0
                    diag += sum_all_neg
                end
            else
                alpha = sum_all_neg / sum_strong_neg
            end

            if isapprox(real(diag), 0, atol=eps(real(Tv)))
                neg_coeff = Tv(0)
                pos_coeff = Tv(0)
            else
                neg_coeff = alpha / diag
                pos_coeff = beta / diag
            end

            nnz = Int(Bp[i])
            for j in nzrange(T, i)
                row = nzindex(T, j)
                sval = nonzeros(T)[j]
                if splitting[row] == C_NODE
                    Bj[nnz] = row
                    if real(sval) < 0
                        Bx[nnz] = abs(neg_coeff * sval)
                    else
                        Bx[nnz] = abs(pos_coeff * sval)
                    end
                    nnz += 1
                end
            end
        end
    end

    m = zeros(Ti, n)
    sum = zero(Ti)
    for i = 1:n
        m[i] = sum
        sum += Ti(splitting[i])
    end
    Bj .= m[Bj] .+ 1

    Bx, Bj, Bp
end
