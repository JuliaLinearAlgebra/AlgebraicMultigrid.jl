abstract type Strength end
struct Classical{T} <: Strength
    θ::T
end
Classical(;θ = 0.25) = Classical(θ)

function (c::Classical)(At::SparseMatrixCSC{Tv,Ti}) where {Ti,Tv}

    θ = c.θ

    m, n = size(At)
    T = abs.(At)

    for i = 1:n
        _m = find_max_off_diag(T, i)
        threshold = θ * _m
        for j in nzrange(T, i)
            if T.rowval[j] != i && T.nzval[j] < threshold
                T.nzval[j] = 0
            end
        end
    end
    
    dropzeros!(T)

    scale_cols_by_largest_entry!(T)

    adjoint(T), T
end

function find_max_off_diag(A, i)
    m = real(zero(eltype(A)))
    for j in nzrange(A, i)
        row = A.rowval[j]
        val = A.nzval[j]
        if row != i
            m = max(m, abs(val))
        end
    end
    m
end

function find_max(A, i)
    m = zero(eltype(A))
    for j in nzrange(A, i)
        row = A.rowval[j]
        val = A.nzval[j]
        m = max(m, val)
    end
    m
end

function scale_cols_by_largest_entry!(A::SparseMatrixCSC)
    n = size(A, 1)
    for i = 1:n
        _m = find_max(A, i)
        for j in nzrange(A, i)
            A.nzval[j] /= _m
        end
    end
    A
end

struct SymmetricStrength{T} <: Strength
    θ::T
end
SymmetricStrength() = SymmetricStrength(0.)

function (s::SymmetricStrength)(A::AbstractMatrix, bsr_flag = false)

    θ = s.θ

    if bsr_flag && θ == 0
        S = SparseMatrixCSC(size(A)...,
                    A.colptr, A.rowval, ones(real(eltype(A)), size(A.rowval)))
        return S, S
    end
    S = abs.(A)
    diags = diag(S)

    for i = 1:size(S, 1)
        eps_Aii = θ * θ * diags[i]
        for j in nzrange(S, i)
            row = S.rowval[j]
            val = S.nzval[j]
            if row != i && val*val < eps_Aii * diags[row]
                S.nzval[j] = 0
            end
        end
    end

    dropzeros!(S)

    scale_cols_by_largest_entry!(S)

    S, S
end
