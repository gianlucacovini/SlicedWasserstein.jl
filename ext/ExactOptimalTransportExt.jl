module ExactOptimalTransportExt

using SlicedWasserstein
using ExactOptimalTransport

"""
    DiscreteMeasure(m::ExactOptimalTransport.FiniteDiscreteMeasure)

The discrete measure with the support points and the probabilities of `m`
(as returned by `OptimalTransport.discretemeasure` for multivariate supports).
"""
function SlicedWasserstein.DiscreteMeasure(m::ExactOptimalTransport.FiniteDiscreteMeasure)
    X = reduce(hcat, [collect(x) for x in m.support])
    return DiscreteMeasure(X, collect(m.p); normalize=false)
end

"""
    discretemeasure(μ::DiscreteMeasure)

Convert `μ` to the probability measure type of OptimalTransport.jl: a `DiscreteNonParametric` if `μ` is 1D,
a `FiniteDiscreteMeasure` (with a vector of points as support) otherwise. Weights are normalized.
"""
function ExactOptimalTransport.discretemeasure(μ::DiscreteMeasure)
    if dimension(μ) == 1
        xs, ps = SlicedWasserstein._merged_support_1d(μ)
        return discretemeasure(xs, ps)
    end
    return discretemeasure([μ.X[:, i] for i in 1:length(μ)], μ.w ./ sum(μ.w))
end

end # module ExactOptimalTransportExt
