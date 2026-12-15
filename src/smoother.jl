"""
    Smoother

Must dispatch on two methods:
    setup_smoother(config::Smoother, A::AbstractMatrix, symmetry)::S
    smooth!(x, smoother::S, b)

Where `S` denotes the smoothers cache which also must hold the matrix A.
"""
abstract type Smoother end
abstract type Sweep end
struct SymmetricSweep <: Sweep
end
struct ForwardSweep <: Sweep
end
struct BackwardSweep <: Sweep
end
struct GaussSeidel{S <: Sweep} <: Smoother
    sweep::S
    iter::Int
end
GaussSeidel(; iter = 1) = GaussSeidel(SymmetricSweep(), iter)
GaussSeidel(s::Sweep; iter = 1) = GaussSeidel(s, iter)

"""
    smooth!(x, smoother, b)

Perform relaxation steps updating the current iterate x in-place:  x ← x + S⁻¹(b − A·x)
Where the smoother stores both, A and an object to apply the smoother action.
"""
smooth!

# Inplace version of smooth!
function (config::Smoother)(A, x, b, symmetry = default_symmetry(A))
    s = setup_smoother(config, A, symmetry)
    smooth!(x, s, b)
    return nothing
end

"""
    setup_smoother(config::Smoother, A::AbstractMatrix, symmetry)

Setup the smoother for matrix A and some symmetry hint. This step here pre-allocates
necessary buffers and precomputes necessary information to efficiently apply the smoother
repeatedly.
"""
function setup_smoother(config::Smoother, A, symmetry)
    error("setup_smoother(config, matrix, symmetry) not dispatched for smoother type $(typeof(config)) and symmetry type $(typeof(symmetry))")
end

# Default smoother scratch vector: at least Float64, so Float32 matrices are
# smoothed in Float64 and the Float64 iterate of a mixed-precision solve fits.
_default_scratch(A) = zeros(promote_type(eltype(A), Float64), size(A, 1))

# Return `tmp`, or, if `x` is wider, a new buffer of the promoted eltype
# (allocated on every call).
function _scratch_for(tmp, x)
    T = promote_type(eltype(tmp), eltype(x))
    return T === eltype(tmp) ? tmp : similar(tmp, T)
end

# The smoothers for these read column `i` of the CSC matrix as its row `i`, see `mirror`.
const MirrorSymmetry = Union{HermitianSymmetry, ComplexSymmetry}

struct FastGSSmoother{S <: Sweep, Tv, Ti, Sym <: MirrorSymmetry}
    A::SparseMatrixCSC{Tv, Ti}
    sweep::S
    iter::Int
    symmetry::Sym
end

function setup_smoother(config::GaussSeidel, A, symmetry::MirrorSymmetry)
    return FastGSSmoother(A, config.sweep, config.iter, symmetry)
end

function smooth!(x, s::FastGSSmoother{S}, b) where {S}
    (; A, iter, symmetry) = s
    for i in 1:iter
        if S === ForwardSweep || S === SymmetricSweep
            gs!(A, b, x, 1, 1, size(A, 1), symmetry)
        end
        if S === BackwardSweep || S === SymmetricSweep
            gs!(A, b, x, size(A, 1), -1, 1, symmetry)
        end
    end
end

function gs!(A::SparseMatrixCSC, b, x, start, step, stop, symmetry)
    n = size(A, 1)
    z = zero(eltype(A))
    # Accumulate in the promoted type so `rsum` stays type-stable when `x` is wider
    # than `A` (e.g. Float32 `A`, Float64 `x`).
    zr = zero(promote_type(eltype(A), eltype(x)))
    @assert size(x,2) == size(b, 2) "x and b must have the same number of columns"
    @inbounds for col in 1:size(x, 2)
        for i in start:step:stop
            rsum = zr
            d = z
            for j in nzrange(A, i)
                row = A.rowval[j]
                val = A.nzval[j]
                d = ifelse(i == row, val, d)
                rsum += ifelse(i == row, zr, mirror(symmetry, val) * x[row, col])
            end
            x[i, col] = ifelse(d == 0, x[i, col], (b[i, col] - rsum) / d)
        end
    end
end

struct Jacobi{T,TX} <: Smoother
    ω::T
    temp::TX
    iter::Int
end
Jacobi(ω; iter=1) = Jacobi(ω, nothing, iter)
Jacobi(ω, x::TX; iter=1) where {T, TX<:AbstractArray{T}} = Jacobi{T,TX}(ω, similar(x), iter)
Jacobi(x::TX, ω=0.5; iter=1) where {T, TX<:AbstractArray{T}} = Jacobi{T,TX}(ω, similar(x), iter)

struct FastJacobiSmoother{Tv, Ti, TX, numT, Sym <: MirrorSymmetry}
    A::SparseMatrixCSC{Tv, Ti}
    iter::Int
    temp::TX
    ω::numT
    symmetry::Sym
end

# A user-supplied `temp` fits only the level it was sized for; other levels get their own.
_jacobi_temp(config, A) =
    config.temp !== nothing && length(config.temp) == size(A, 1) ? config.temp : _default_scratch(A)

function setup_smoother(config::Jacobi, A, symmetry::MirrorSymmetry)
    temp = _jacobi_temp(config, A)
    return FastJacobiSmoother(A, config.iter, temp, config.ω, symmetry)
end

function smooth!(x, jacobi::FastJacobiSmoother, b)

    (; A, ω, iter, symmetry) = jacobi
    # `temp` holds a copy of the current iterate, so it must be as wide as `x`.
    temp = _scratch_for(jacobi.temp, x)
    one = Base.one(eltype(A))
    z = zero(eltype(A))
    zr = zero(promote_type(eltype(A), eltype(temp)))
    for _ in 1:iter
        @inbounds for col = 1:size(x, 2)
            for i = 1:size(A, 1)
                temp[i] = x[i, col]
            end

            for i = 1:size(A, 1)
                rsum = zr
                diag = z

                for j in nzrange(A, i)
                    row = A.rowval[j]
                    val = A.nzval[j]

                    diag = ifelse(row == i, val, diag)
                    rsum += ifelse(row == i, zr, mirror(symmetry, val) * temp[row])
                end

                xcand = (one - ω) * temp[i] + ω * ((b[i, col] - rsum) / diag)
                x[i, col] = ifelse(diag == z, x[i, col], xcand)
            end
        end
    end
end


struct JacobiSmoother{Tv, Ti, TX, TX2, numT}
    A::SparseMatrixCSC{Tv, Ti}
    iter::Int
    temp::TX
    diagvals::TX2
    ω::numT
end

function setup_smoother(config::Jacobi, A, symmetry::NoSymmetry)
    temp = _jacobi_temp(config, A)
    return JacobiSmoother(A, config.iter, temp, collect(diag(A)), config.ω)
end

function smooth!(x, jacobi::JacobiSmoother, b)
    (; A, iter, diagvals, ω) = jacobi
    # `temp` holds the residual `A * x - b`, so it must be as wide as `x`.
    temp = _scratch_for(jacobi.temp, x)
    for _ in 1:iter
        for col = 1:size(x, 2)
            mul!(temp, A, @view(x[:, col]))
            temp .-= @view(b[:, col])
            for i in 1:size(x, 1)
                d = diagvals[i]
                if !iszero(d)
                    x[i, col] -= ω * temp[i] / d
                end
            end
        end
    end
end

struct SOR{S <: Sweep, T} <: Smoother
    ω::T
    sweep::S
    iter::Int
end

SOR(ω; iter = 1) = SOR(ω, SymmetricSweep(), iter)
SOR(ω, s::Sweep) = SOR(ω, s, 1)

struct FastSORSmoother{S <: Sweep, Tv, Ti, numT, Sym <: MirrorSymmetry}
    A::SparseMatrixCSC{Tv, Ti}
    sweep::S
    iter::Int
    ω::numT
    symmetry::Sym
end

function setup_smoother(config::SOR, A, symmetry::MirrorSymmetry)
    return FastSORSmoother(A, config.sweep, config.iter, config.ω, symmetry)
end

function smooth!(x, sor::FastSORSmoother{S}, b) where {S<:Sweep}
    (; A, symmetry) = sor
    for i in 1:sor.iter
        if S === ForwardSweep || S === SymmetricSweep
            sor_step!(A, b, x, sor.ω, 1, 1, size(A, 1), symmetry)
        end
        if S === BackwardSweep || S === SymmetricSweep
            sor_step!(A, b, x, sor.ω, size(A, 1), -1, 1, symmetry)
        end
    end
end

function sor_step!(A, b, x, ω, start, step, stop, symmetry)
    n = size(A, 1)
    z = zero(eltype(A))
    zr = zero(promote_type(eltype(A), eltype(x)))  # see gs!
    @inbounds for col in 1:size(x, 2)
        for i in start:step:stop
            rsum = zr
            d = z
            for j in nzrange(A, i)
                row = A.rowval[j]
                val = A.nzval[j]
                d = ifelse(i == row, val, d)
                rsum += ifelse(i == row, zr, mirror(symmetry, val) * x[row, col])
            end
            x[i, col] = ifelse(d == 0, x[i, col], (1 - ω) * x[i, col] + (ω / d) * (b[i, col] - rsum))
        end
    end
end

# This is essentially the same as IterativeSolvers.jl/src/stationary_sparse.jl to iron out the interface
# TODO move this into a smoother package to be maintained separately.

struct DiagonalIndices{Tv, Ti <: Integer}
    matrix::SparseMatrixCSC{Tv,Ti}
    diag::Vector{Ti}
end

function DiagonalIndices(A::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    # Check square?
    diag = Vector{Ti}(undef, A.n)

    for col = 1 : A.n
        r1 = Int(A.colptr[col])
        r2 = Int(A.colptr[col + 1] - 1)
        r1 = searchsortedfirst(A.rowval, col, r1, r2, Base.Order.Forward)
        if r1 > r2 || A.rowval[r1] != col || iszero(A.nzval[r1])
            throw(LinearAlgebra.SingularException(col))
        end
        diag[col] = r1
    end

    DiagonalIndices(A, diag)
end

function smooth!(y::AbstractVecOrMat{Tv}, D::DiagonalIndices{Tv,Ti}, x::AbstractVecOrMat{Tv}) where {Tv,Ti}
    for system_index in axes(x, 2)
        @inbounds for row = 1 : D.matrix.n
            y[row, system_index] = x[row, system_index] / D.matrix.nzval[D.diag[row]]
        end
    end
    y
end

@inline Base.getindex(d::DiagonalIndices, i::Int) = d.diag[i]

struct FastLowerTriangular{Tv,Ti}
    matrix::SparseMatrixCSC{Tv,Ti}
    diag::DiagonalIndices{Tv,Ti}
end

struct FastUpperTriangular{Tv,Ti}
    matrix::SparseMatrixCSC{Tv,Ti}
    diag::DiagonalIndices{Tv,Ti}
end

struct StrictlyUpperTriangular{Tv,Ti}
    matrix::SparseMatrixCSC{Tv,Ti}
    diag::DiagonalIndices{Tv,Ti}
end

struct StrictlyLowerTriangular{Tv,Ti}
    matrix::SparseMatrixCSC{Tv,Ti}
    diag::DiagonalIndices{Tv,Ti}
end

"""
Forward substitution for the FastLowerTriangular type
"""
function forward_sub!(F::FastLowerTriangular, x::AbstractVecOrMat)
    A = F.matrix

    for system_index in 1:size(x, 2)
        @inbounds for col = 1 : A.n
            # Solve for diagonal element
            idx = F.diag[col]
            d   = A.nzval[idx]
            x[col, system_index] /= d

            # Substitute next values involving x[col, system_index]
            for i = idx + 1 : (A.colptr[col + 1] - 1)
                x[A.rowval[i], system_index] -= A.nzval[i] * x[col, system_index]
            end
        end
    end

    x
end

"""
Forward substitution
"""
function forward_sub!(α, F::FastLowerTriangular, x::AbstractVecOrMat, β, y::AbstractVecOrMat)
    A = F.matrix

    for system_index in 1:size(x, 2)
        @inbounds for col = 1 : A.n
            # Solve for diagonal element
            idx = F.diag[col]
            d   = A.nzval[idx]
            x[col, system_index] = α * x[col, system_index] / d + β * y[col, system_index]

            # Substitute next values involving x[col, system_index]
            for i = idx + 1 : (A.colptr[col + 1] - 1)
                x[A.rowval[i], system_index] -= A.nzval[i] * x[col, system_index]
            end
        end
    end

    return x
end


"""
Backward substitution for the FastUpperTriangular type
"""
function backward_sub!(F::FastUpperTriangular, x::AbstractVecOrMat)
    A = F.matrix

    for system_index in axes(x, 2)
        @inbounds for col = A.n : -1 : 1
            # Solve for diagonal element
            idx = F.diag[col]
            d   = A.nzval[idx]
            x[col, system_index] /= d

            # Substitute next values involving x[col, system_index]
            for i = A.colptr[col] : idx - 1
                x[A.rowval[i], system_index] -= A.nzval[i] * x[col, system_index]
            end
        end
    end

    return x
end

function backward_sub!(α, F::FastUpperTriangular, x::AbstractVecOrMat, β, y::AbstractVecOrMat)
    A = F.matrix

    for system_index in axes(x, 2)
        @inbounds for col = A.n : -1 : 1
            # Solve for diagonal element
            idx = F.diag[col]
            d   = A.nzval[idx]
            x[col, system_index] = α * x[col, system_index] / d + β * y[col, system_index]

            # Substitute next values involving x[col, system_index]
            for i = A.colptr[col] : idx - 1
                x[A.rowval[i], system_index] -= A.nzval[i] * x[col, system_index]
            end
        end
    end

    return x
end

"""
Computes z := α * U * x + β * y. Because U is StrictlyUpperTriangular
one can set z = x and update x in-place as x := α * U * x + β * y.
"""
function gauss_seidel_multiply!(α, U::StrictlyUpperTriangular, x::AbstractVecOrMat, β, y::AbstractVecOrMat, z::AbstractVecOrMat)
    A = U.matrix

    for system_index in axes(x, 2)
        for col = 1 : A.n
            αx = α * x[col, system_index]
            diag_index = U.diag[col]
            @inbounds for j = A.colptr[col] : diag_index - 1
                z[A.rowval[j], system_index] += A.nzval[j] * αx
            end
            z[col, system_index] = β * y[col, system_index]
        end
    end

    return z
end

"""
Computes z := α * L * x + β * y. Because A is StrictlyLowerTriangular
one can set z = x and update x in-place as x := α * L * x + β * y.
"""
function gauss_seidel_multiply!(α, L::StrictlyLowerTriangular, x::AbstractVecOrMat, β, y::AbstractVecOrMat, z::AbstractVecOrMat)
    A = L.matrix

    for system_index in axes(x, 2)
        for col = A.n : -1 : 1
            αx = α * x[col, system_index]
            z[col, system_index] = β * y[col, system_index]
            @inbounds for j = L.diag[col] + 1 : (A.colptr[col + 1] - 1)
                z[A.rowval[j], system_index] += A.nzval[j] * αx
            end
        end
    end

    return z
end

struct ForwardGaussSeidelSmoother{Tv, Ti}
    U::StrictlyUpperTriangular{Tv, Ti}
    L::FastLowerTriangular{Tv, Ti}
    iter::Int
end

function setup_smoother(config::GaussSeidel{<:ForwardSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    ForwardGaussSeidelSmoother(StrictlyUpperTriangular(A, D), FastLowerTriangular(A, D), config.iter)
end

function smooth!(x, s::ForwardGaussSeidelSmoother, b)
    T = eltype(x)
    for i in 1:s.iter
        # x ← L \ (-U * x + b)
        gauss_seidel_multiply!(-one(T), s.U, x, one(T), b, x)
        forward_sub!(s.L, x)
    end
    return nothing
end

struct BackwardGaussSeidelSmoother{Tv, Ti}
    U::FastUpperTriangular{Tv, Ti}
    L::StrictlyLowerTriangular{Tv, Ti}
    iter::Int
end

function setup_smoother(config::GaussSeidel{<:BackwardSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    BackwardGaussSeidelSmoother(FastUpperTriangular(A, D), StrictlyLowerTriangular(A, D), config.iter)
end

function smooth!(x, s::BackwardGaussSeidelSmoother, b)
    T = eltype(x)
    for i in 1:s.iter
        # x ← U \ (-L * x + b)
        gauss_seidel_multiply!(-one(T), s.L, x, one(T), b, x)
        backward_sub!(s.U, x)
    end
    return nothing
end

struct SymmetricGaussSeidelSmoother{Tv, Ti}
    sL::StrictlyLowerTriangular{Tv, Ti}
    sU::StrictlyUpperTriangular{Tv, Ti}
    L::FastLowerTriangular{Tv, Ti}
    U::FastUpperTriangular{Tv, Ti}
    iter::Int
end

function setup_smoother(config::GaussSeidel{<:SymmetricSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    return SymmetricGaussSeidelSmoother(
        StrictlyLowerTriangular(A, D),
        StrictlyUpperTriangular(A, D),
        FastLowerTriangular(A, D),
        FastUpperTriangular(A, D),
        config.iter
    )
end

function smooth!(x, s::SymmetricGaussSeidelSmoother, b)
    T = eltype(x)
    for i in 1:s.iter
        # x ← L \ (-U * x + b)
        gauss_seidel_multiply!(-one(T), s.sU, x, one(T), b, x)
        forward_sub!(s.L, x)

        # x ← U \ (-L * x + b)
        gauss_seidel_multiply!(-one(T), s.sL, x, one(T), b, x)
        backward_sub!(s.U, x)
    end
    return nothing
end

# SOR builds the next iterate in a scratch array, which must match `x` in shape and
# fit its values. Block solves (several columns) get a new array on every call.
_sor_tmp(tmp, x) = size(tmp) == size(x) ? _scratch_for(tmp, x) :
    similar(x, promote_type(eltype(tmp), eltype(x)))

struct ForwardSORSmoother{Tv, Ti, vecT, numT}
    U::StrictlyUpperTriangular{Tv, Ti}
    L::FastLowerTriangular{Tv, Ti}
    tmp::vecT
    iter::Int
    ω::numT
end

function setup_smoother(config::SOR{<:ForwardSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    return ForwardSORSmoother(StrictlyUpperTriangular(A, D), FastLowerTriangular(A, D), _default_scratch(A), config.iter, config.ω)
end

function smooth!(x, s::ForwardSORSmoother, b)
    T = eltype(x)
    tmp = _sor_tmp(s.tmp, x)
    for i in 1:s.iter
        # tmp = b - U * x
        gauss_seidel_multiply!(-one(T), s.U, x, one(T), b, tmp)

        # tmp = ω * inv(L) * tmp + (1 - ω) * x
        forward_sub!(s.ω, s.L, tmp, one(T) - s.ω, x)

        copy!(x, tmp)
    end
    return nothing
end

struct BackwardSORSmoother{Tv, Ti, vecT, numT}
    U::FastUpperTriangular{Tv, Ti}
    L::StrictlyLowerTriangular{Tv, Ti}
    tmp::vecT
    iter::Int
    ω::numT
end

function setup_smoother(config::SOR{<:BackwardSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    return BackwardSORSmoother(FastUpperTriangular(A, D), StrictlyLowerTriangular(A, D), _default_scratch(A), config.iter, config.ω)
end

function smooth!(x, s::BackwardSORSmoother, b)
    T = eltype(x)
    tmp = _sor_tmp(s.tmp, x)
    for i in 1:s.iter
        # tmp = b - L * x
        gauss_seidel_multiply!(-one(T), s.L, x, one(T), b, tmp)

        # tmp = ω * inv(U) * tmp + (1 - ω) * x
        backward_sub!(s.ω, s.U, tmp, one(T) - s.ω, x)

        copy!(x, tmp)
    end
    return nothing
end

struct SymmetricSORSmoother{Tv, Ti, vecT, numT}
    sL::StrictlyLowerTriangular{Tv, Ti}
    sU::StrictlyUpperTriangular{Tv, Ti}
    L::FastLowerTriangular{Tv, Ti}
    U::FastUpperTriangular{Tv, Ti}
    tmp::vecT
    iter::Int
    ω::numT
end

function setup_smoother(config::SOR{<:SymmetricSweep}, A, symmetry::NoSymmetry)
    D = DiagonalIndices(A)
    return SymmetricSORSmoother(
        StrictlyLowerTriangular(A, D),
        StrictlyUpperTriangular(A, D),
        FastLowerTriangular(A, D),
        FastUpperTriangular(A, D),
        _default_scratch(A),
        config.iter,
        config.ω,
    )
end

function smooth!(x, s::SymmetricSORSmoother, b)
    T = eltype(x)
    tmp = _sor_tmp(s.tmp, x)
    for i in 1:s.iter
        # tmp = b - U * x
        gauss_seidel_multiply!(-one(T), s.sU, x, one(T), b, tmp)

        # tmp = ω * inv(L) * tmp + (1 - ω) * x
        forward_sub!(s.ω, s.L, tmp, one(T) - s.ω, x)

        copy!(x, tmp)

        # tmp = b - L * x
        gauss_seidel_multiply!(-one(T), s.sL, x, one(T), b, tmp)

        # tmp = ω * inv(U) * tmp + (1 - ω) * x
        backward_sub!(s.ω, s.U, tmp, one(T) - s.ω, x)

        copy!(x, tmp)
    end
    return nothing
end
