precs_matrix(A) = A
precs_matrix(A::AbstractSparseMatrixCSC) = SparseMatrixCSC(A)

"""
    SmoothedAggregationPreconBuilder(;blocksize=1, kwargs...)

Return callable object constructing a left smoothed aggregation algebraic multigrid preconditioner
to be used with the `precs` API of LinearSolve.
"""
struct SmoothedAggregationPreconBuilder{Tk}
    blocksize::Int
    kwargs::Tk
end

function SmoothedAggregationPreconBuilder(; blocksize = 1, kwargs...)
    return SmoothedAggregationPreconBuilder(blocksize, kwargs)
end

function (b::SmoothedAggregationPreconBuilder)(A, p)
    return (aspreconditioner(smoothed_aggregation(precs_matrix(A), Val{b.blocksize}; b.kwargs...)), I)
end


"""
   RugeStubenPreconBuilder(;blocksize=1, kwargs...)

Return callable object constructing a  left algebraic multigrid preconditioner after Ruge & Stüben
to be used with the `precs` API of LinearSolve.
"""
struct RugeStubenPreconBuilder{Tk}
    blocksize::Int
    kwargs::Tk
end

function RugeStubenPreconBuilder(; blocksize = 1, kwargs...)
    return RugeStubenPreconBuilder(blocksize, kwargs)
end

function (b::RugeStubenPreconBuilder)(A, p)
    return (aspreconditioner(ruge_stuben(precs_matrix(A), Val{b.blocksize}; b.kwargs...)), I)
end
