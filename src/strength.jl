abstract type Strength end
struct Classical{T} <: Strength
    θ::T
end
Classical(;θ = 0.25) = Classical(θ)

real_copy(A::AbstractMatrix{<:Real}) = copy(A)
real_copy(A) = with_nonzeros(copy(A), real.(nonzeros(A)))

function (c::Classical)(At)

    θ = c.θ

    m, n = size(At)
    T = real_copy(At)

    for i = 1:n
        _m = find_max_off_diag(T, i)
        threshold = θ * _m
        for j in nzrange(T, i)
            row = nzindex(T, j)
            val = nonzeros(T)[j]

            if row != i
                if abs(val) >= threshold
                    nonzeros(T)[j] = abs(val)
                else
                    nonzeros(T)[j] = 0
                end
            end

        end
    end
    
    drop_zeros!(T)

    scale_cols_by_largest_entry!(T)

    adjoint(T), T
end

function find_max_off_diag(A, i)
    m = real(zero(eltype(A)))
    for j in nzrange(A, i)
        row = nzindex(A, j)
        val = nonzeros(A)[j]
        if row != i
            m = max(m, abs(val))
        end
    end
    m
end

function find_max(A, i)
    m = zero(eltype(A))
    for j in nzrange(A, i)
        row = nzindex(A, j)
        val = nonzeros(A)[j]
        m = max(m, val)
    end
    m
end

function scale_cols_by_largest_entry!(A)
    n = size(A, 1)
    for i = 1:n
        _m = find_max(A, i)
        for j in nzrange(A, i)
            nonzeros(A)[j] /= _m
        end
    end
    A
end

struct SymmetricStrength{T} <: Strength
    θ::T
end
SymmetricStrength() = SymmetricStrength(0.)

function (s::SymmetricStrength{T})(A::AbstractMatrix{<: Real}, bsr_flag = false) where {T}

    θ = s.θ

    if bsr_flag && θ == 0
        S = with_nonzeros(A, ones(eltype(A), length(nonzeros(A))))
        return S, S
    else
        S = copy(A)
    end
    n = size(A, 1)
    diags = Vector{eltype(A)}(undef, n)

    for i = 1:n
        diag = zero(eltype(A))
        for j in nzrange(A, i)
            row = nzindex(A, j)
            val = nonzeros(A)[j]
            if row == i
                diag += val
            end
        end
        diags[i] = norm(diag)
    end

    for i = 1:n
        eps_Aii = θ * θ * diags[i]
        for j in nzrange(A, i)
            row = nzindex(A, j)
            val = nonzeros(A)[j]
            if row != i
                if val*val < eps_Aii * diags[row]
                    nonzeros(S)[j] = 0
                end
            end
        end
    end

    drop_zeros!(S)

    nonzeros(S) .= abs.(nonzeros(S))
    scale_cols_by_largest_entry!(S)    

    S, S
end

function (s::SymmetricStrength{T})(A::AbstractMatrix{<: Complex}, bsr_flag = false) where {T}
    return error("Symmetric strength not implemented for complex matrices.")
end
