module AlgebraicMultigrid

using TimerOutputs
using Reexport
using LinearAlgebra
using LinearSolve
using SparseArrays
using SparseArrays: AbstractSparseMatrixCSC
using Printf
@reexport import CommonSolve: solve, solve!, init
using Reexport

using LinearAlgebra: rmul!, qr

include("utils.jl")
export approximate_spectral_radius

include("strength.jl")
export Classical, SymmetricStrength

include("splitting.jl")
export RS

include("gallery.jl")
export poisson

include("smoother.jl")
export GaussSeidel, SymmetricSweep, ForwardSweep, BackwardSweep,
        JacobiProlongation, SOR

include("coarse_solver.jl")

include("multilevel.jl")
export RugeStubenAMG, SmoothedAggregationAMG, RootNodeAMG

include("classical.jl")
export ruge_stuben

include("aggregate.jl")
export StandardAggregation

include("aggregation.jl")
export fit_candidates, smoothed_aggregation

include("energy.jl")
export EnergyProlongation, RowFilter

include("rootnode.jl")
export root_node_amg

include("preconditioner.jl")
export aspreconditioner

include("precs.jl")
export SmoothedAggregationPreconBuilder, RugeStubenPreconBuilder, RootNodePreconBuilder

end # module
