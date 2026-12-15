function ruge_stuben(_A::Union{Symmetric, Hermitian}, args...; kwargs...)
    A, symmetry = get_symmetry_and_data(_A)
    return ruge_stuben(A, args...; symmetry, kwargs...)
end

function ruge_stuben(A::TA,
                ::Type{Val{bs}}=Val{1};
                strength = Classical(0.25),
                symmetry = default_symmetry(A),
                CF = RS(),
                presmoother = GaussSeidel(),
                postsmoother = GaussSeidel(),
                max_levels = 10,
                max_coarse = 10,
                verbose = false,
                coarse_solver = _default_coarse_solver(A), kwargs...) where {Ti,Tv,bs,TA<:SparseMatrixCSC{Ti,Tv}}

    # fails if near null space `B` is provided
    haskey(kwargs, :B) && kwargs[:B] !== nothing && error("near null space `B` is only supported for smoothed aggregation AMG, not Ruge-Stüben AMG.")

    levels = Vector{Level{TA, Adjoint{Ti, TA}, TA}}()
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

    @timeit_debug "coarse solver setup" cs = coarse_solver(A)
    ml = MultiLevel(levels, A, cs, presmoother, postsmoother, w)
    _log_hierarchy(ml, verbose)
    return ml
end

function extend_hierarchy_rs!(levels, strength, CF, A::SparseMatrixCSC{Ti,Tv}, presmoother, postsmoother, symmetry) where {Ti,Tv}
    At = rows_as_columns(A, symmetry)
    @timeit_debug "strength" S, T = strength(At)
    @timeit_debug "splitting" splitting = CF(S)
    @timeit_debug "interpolation" P, R = direct_interpolation(At, T, splitting, symmetry)
    size(P, 2) == 0 && return A, true
    @timeit_debug "RAP" RAP = R * A * P

    @timeit_debug "smoother setup" begin
        pre = setup_smoother(presmoother, A, symmetry)
        post = setup_smoother(postsmoother, A, symmetry)
        push!(levels, Level(A, P, R, pre, post))
    end

    return RAP, false
end

# Column `i` of `At` holds row `i` of the matrix to be interpolated.
function direct_interpolation(At, T, splitting, symmetry = NoSymmetry())
    T = typeof(At)(T)
    fill!(T.nzval, eltype(At)(1))
    T .= At .* T
    
    @timeit_debug "di pass1" Pp = rs_direct_interpolation_pass1(T, splitting)
    @timeit_debug "di pass2" Px, Pj, Pp = rs_direct_interpolation_pass2(At, T, splitting, Pp)
    # `Px` holds the transpose of the interpolation: R = Pᵀ for ComplexSymmetry, R = Pᴴ otherwise.
    symmetry isa ComplexSymmetry || conj!(Px)
    R = SparseMatrixCSC(isempty(Pj) ?  0 : maximum(Pj), size(At, 1), Pp, Pj, Px)
    P = symmetry isa ComplexSymmetry ? conj(R)' : R'

    P, R
end

# calculates the number of nonzeros in each column of the interpolation matrix
function rs_direct_interpolation_pass1(T, splitting)
    n = size(T, 2)
    Bp = ones(Int, n+1)
    nnzplus1 = 1
    for i = 1:n
        if splitting[i] == C_NODE
            nnzplus1 += 1
        else
            for j in nzrange(T, i)
                row = T.rowval[j]
                if splitting[row] == C_NODE
                    nnzplus1 += 1
                end
            end
        end
        Bp[i+1] = nnzplus1
    end
    Bp
 end


function rs_direct_interpolation_pass2(At::SparseMatrixCSC{Tv,Ti},
                                                T::SparseMatrixCSC{Tv, Ti},
                                                splitting::Vector{Ti},
                                                Bp::Vector{Ti}) where {Tv,Ti}
                                                
    Bx = zeros(Tv, Bp[end] - 1)
    Bj = zeros(Ti, Bp[end] - 1)

    n = size(At, 1)

    for i = 1:n
        if splitting[i] == C_NODE
            Bj[Bp[i]] = i
            Bx[Bp[i]] = 1
        else
            diag = zero(Tv)
            for j in nzrange(At, i)
                if At.rowval[j] == i
                    diag += At.nzval[j]
                end
            end
            # Couplings are split by their sign relative to the diagonal.
            ref = iszero(diag) ? one(Tv) : diag
            isneg(a) = real(a * conj(ref)) < 0

            sum_strong_pos = zero(Tv)
            sum_strong_neg = zero(Tv)
            for j in nzrange(T, i)
                row = T.rowval[j]
                sval = T.nzval[j]
                if splitting[row] == C_NODE
                    if isneg(sval)
                        sum_strong_neg += sval
                    else
                        sum_strong_pos += sval
                    end
                end
            end
            sum_all_pos = zero(Tv)
            sum_all_neg = zero(Tv)
            for j in nzrange(At, i)
                row = At.rowval[j]
                aval = At.nzval[j]
                if row != i
                    if isneg(aval)
                        sum_all_neg += aval
                    else
                        sum_all_pos += aval
                    end
                end
            end

            if sum_strong_pos == 0
                beta = zero(diag)
                diag += sum_all_pos
            else
                beta = sum_all_pos / sum_strong_pos
            end

            if sum_strong_neg == 0
                alpha = zero(diag)
            else
                alpha = sum_all_neg / sum_strong_neg
            end

            if abs(diag) <= eps(real(Tv))
                neg_coeff = Tv(0)
                pos_coeff = Tv(0)
            else
                neg_coeff = -alpha / diag
                pos_coeff = -beta / diag
            end

            nnz = Bp[i]
            for j in nzrange(T, i)
                row = T.rowval[j]
                sval = T.nzval[j]
                if splitting[row] == C_NODE
                    Bj[nnz] = row
                    if isneg(sval)
                        Bx[nnz] = neg_coeff * sval
                    else
                        Bx[nnz] = pos_coeff * sval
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
        sum += splitting[i]
    end
    Bj .= m[Bj] .+ 1

    Bx, Bj, Bp
end
