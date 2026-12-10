# Algebraic Multigrid (AMG)


| **Build Status**|
|:----------------------------------------------------------------:|
| [![Build Status](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl/workflows/CI/badge.svg)](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl/actions?query=workflow%3ACI)  |

This package lets you solve sparse linear systems using Algebraic Multigrid (AMG). This works especially well for symmetric positive definite matrices.

## Usage

### Using the CommonSolve interface

This is highest level API. It internally creates the multilevel object 
and calls the multigrid cycling `_solve`. 

```julia
A = poisson(100); 
b = rand(100);
solve(A, b, RugeStubenAMG(), maxiter = 1, abstol = 1e-6)
```

### Multigrid cycling

```julia
using AlgebraicMultigrid

A = poisson(1000) # Creates a sample symmetric positive definite sparse matrix
ml = ruge_stuben(A) # Construct a Ruge-Stuben solver
# Multilevel Solver
# -----------------
# Operator Complexity: 1.9859906604402935
# Grid Complexity: 1.99
# No. of Levels: 8
# Coarse Solver: AMG.Pinv()
# Level     Unknowns     NonZeros
# -----     --------     --------
#     1         1000         2998 [50.35%]
#     2          500         1498 [25.16%]
#     3          250          748 [12.56%]
#     4          125          373 [ 6.26%]
#     5           62          184 [ 3.09%]
#     6           31           91 [ 1.53%]
#     7           15           43 [ 0.72%]
#     8            7           19 [ 0.32%]


AlgebraicMultigrid._solve(ml, A * ones(1000)) # should return ones(1000)
```

### As a Preconditioner
You can use AMG as a preconditioner for Krylov methods such as Conjugate Gradients.
```julia
import IterativeSolvers: cg
p = aspreconditioner(ml)
c = cg(A, A*ones(1000), Pl = p)
```


### As a preconditioner with LinearSolve.jl

`RugeStubenPreconBuilder`, `SmoothedAggregationPreconBuilder` and `RootNodePreconBuilder` work with the
[`precs` API](https://docs.sciml.ai/LinearSolve/stable/basics/Preconditioners/#Specifying-Preconditioners)
of LinearSolve.jl

```julia
A = poisson( (100,100) )
u0= rand(size(A,1))
b=A*u0

prob = LinearProblem(A, b)
strategy = KrylovJL_CG(precs = RugeStubenPreconBuilder())
sol = solve(prob, strategy, atol=1.0e-14)

strategy = KrylovJL_CG(precs = SmoothedAggregationPreconBuilder())
sol = solve(prob, strategy, atol=1.0e-14)

strategy = KrylovJL_CG(precs = RootNodePreconBuilder())
sol = solve(prob, strategy, atol=1.0e-14)
```

## Near null space and vector problems

`smoothed_aggregation` and `root_node_amg` accept the near null space as columns of `B`,
e.g. the rigid body modes in elasticity. For vector problems pass the number of unknowns per node,
which must be numbered consecutively, to aggregate nodes instead of single unknowns:

```julia
ml = smoothed_aggregation(K; B = rigid_body_modes, dofs_per_node = 3)
```

## Energy-minimizing prolongation

`EnergyProlongation` minimizes the energy of the prolongator on a fixed sparsity pattern
while interpolating `B` exactly. It replaces the Jacobi smoothing of smoothed aggregation,

```julia
ml = smoothed_aggregation(K; B = rigid_body_modes, dofs_per_node = 3, smooth = EnergyProlongation())
```

and is the default of root-node AMG, which keeps one coarse node per aggregate and
interpolates it by injection:

```julia
A = poisson((100, 100))
ml = root_node_amg(A, smooth = EnergyProlongation(degree = 2, prefilter = RowFilter(θ = 0.2)))
```

`degree` widens the sparsity pattern and `RowFilter` drops small entries before or after the minimization.
Root-node AMG has fewer coarse unknowns than there are rigid body modes per aggregate. In elasticity it therefore
needs a larger `degree` (2 in 2D and 3 in 3D on structured test problems); prefer energy-minimizing smoothed aggregation there.

## Custom smoothers

To use a custom smoother please dispatch
```julia
setup_smoother(config::Smoother, A::AbstractMatrix, symmetry)::S
smooth!(x, smoother::S, b)
```
Where `S` denotes the smoothers cache which also must hold the matrix A.
`smooth!` performs relaxation steps updating the current iterate x in-place:  x ← x + S⁻¹(b − A·x).

##  Coarse solver

Users can choose from different coarse solvers.
* AlgebraicMultigrid.LinearSolveWrapper(alg) where alg is any LinearSolve.jl solver (https://docs.sciml.ai/LinearSolve/stable/basics/algorithm_selection/#Algorithm-Categories)
* AlgebraicMultigrid.QRSolver
* AlgebraicMultigrid.Pinv

## Features and Roadmap

This package currently supports:

AMG Styles:
* Ruge-Stuben Solver
* Smoothed Aggregation (SA) with handling of user-provided near null spaces
* Root-Node AMG with handling of user-provided near null spaces
* Energy-minimizing prolongation for both

Strength of Connection:
* Classical Strength of Connection
* Symmetric Strength of Connection

Smoothers:
* Gauss Seidel (Symmetric, Forward, Backward)
* Damped Jacobi
* SOR and SSOR

Cycling:
* V, W and F cycles

In the future, this package will support:
1. Other splitting methods (like CLJP)
2. AMLI cycles
3. Shared-memory parallelization of relevant internal functions

#### Acknowledgements
This package has been heavily inspired by the [`PyAMG`](http://github.com/pyamg/pyamg) project.
