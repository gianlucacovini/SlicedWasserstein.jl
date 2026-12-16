module DistributionsExt

using SlicedWasserstein
using Distributions

"""
    DiscreteMeasure(d::DiscreteNonParametric)

The 1D discrete measure with the support and the probabilities of `d`.
"""
function SlicedWasserstein.DiscreteMeasure(d::DiscreteNonParametric)
    return DiscreteMeasure(support(d), probs(d); normalize=false)
end

"""
    DiscreteNonParametric(μ::DiscreteMeasure)

The univariate distribution of a 1D discrete measure `μ`
(weights normalized to probabilities, repeated support points merged).
"""
function Distributions.DiscreteNonParametric(μ::DiscreteMeasure)
    xs, ps = SlicedWasserstein._merged_support_1d(μ)
    return DiscreteNonParametric(xs, ps)
end

end # module DistributionsExt
