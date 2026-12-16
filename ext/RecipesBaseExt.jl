module RecipesBaseExt

using SlicedWasserstein
using RecipesBase

# Plot recipe: `plot(μ)`, `plot!(μ)`, `plot!(plt, μ)`, `scatter(μ)` and the layouts of Plots.jl work on a `DiscreteMeasure`.
#
# Scatter plot of the support of `μ`, the size of each marker is proportional to the corresponding weight
# (`markersize` is the size of a point of average weight).
# `dims` selects the coordinates to plot: `(i,)` for a 1D plot, `(i, j)` for a 2D plot.
@recipe function f(μ::DiscreteMeasure; dims = (1, 2), markersize = 6)
    X = μ.X
    d, n = size(X)

    if d < maximum(dims)
        throw(ArgumentError("Cannot plot dims=$dims for dimension d=$d"))
    end

    mass = sum(μ.w)
    (mass > 0) || throw(ArgumentError("Cannot plot a measure with zero total mass"))

    seriestype := :scatter
    markersize := markersize .* μ.w .* n ./ mass
    seriescolor --> :blue
    label --> nothing

    if length(dims) == 1
        return X[dims[1], :], zeros(n)
    elseif length(dims) == 2
        aspect_ratio --> :equal
        return X[dims[1], :], X[dims[2], :]
    else
        throw(ArgumentError("Can only plot 1D or 2D projections"))
    end
end

end # module RecipesBaseExt
