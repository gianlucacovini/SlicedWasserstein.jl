module SlicedWasserstein

using LinearAlgebra
using Random
using Statistics
using StatsBase

export DiscreteMeasure, dimension, total_mass, sort_1d, print_full
export sample_directions, radon_project, radon_project!
export ot1d, OT1dResult, sliced_wasserstein
export sw_gradient, sw_barycenter
export sw_kmeans

# deprecated (v0.1 names)
export SOT, OT1d, grad, SWBarycenters_free_supp, SWk_means

include("types.jl")
include("utils.jl")
include("projection.jl")
include("ot1d.jl")
include("sliced_wasserstein.jl")
include("barycenter.jl")
include("kmeans.jl")
include("deprecated.jl")

end # module SlicedWasserstein
