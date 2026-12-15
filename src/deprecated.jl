
# Names of v0.1, kept working with a deprecation warning.

"""
    SOT(μ, ν; kwargs...)

!!! warning "Deprecated"
    Use [`sliced_wasserstein`](@ref).
"""
function SOT(μ::DiscreteMeasure, ν::DiscreteMeasure; kwargs...)
    Base.depwarn("`SOT` is deprecated, use `sliced_wasserstein` instead.", :SOT)
    return sliced_wasserstein(μ, ν; kwargs...)
end

"""
    OT1d(μ, ν; kwargs...)

!!! warning "Deprecated"
    Use [`ot1d`](@ref).
"""
function OT1d(μ::DiscreteMeasure, ν::DiscreteMeasure; kwargs...)
    Base.depwarn("`OT1d` is deprecated, use `ot1d` instead.", :OT1d)
    return ot1d(μ, ν; kwargs...)
end

"""
    grad(μ, ν; kwargs...)

!!! warning "Deprecated"
    Use [`sw_gradient`](@ref).
"""
function grad(μ::DiscreteMeasure, ν::DiscreteMeasure; kwargs...)
    Base.depwarn("`grad` is deprecated, use `sw_gradient` instead.", :grad)
    return sw_gradient(μ, ν; kwargs...)
end

"""
    SWBarycenters_free_supp(measures; save_it=false, kwargs...)

!!! warning "Deprecated"
    Use [`sw_barycenter`](@ref); to record the iterates pass a `callback`.
    The step size `η` is now dimensionless (see [`sw_barycenter`](@ref)), `η=nothing` selects the default.
"""
function SWBarycenters_free_supp(measures::AbstractVector; save_it::Bool=false, η::Union{Real, Nothing}=nothing, kwargs...)
    Base.depwarn("`SWBarycenters_free_supp` is deprecated, use `sw_barycenter` instead.", :SWBarycenters_free_supp)

    measures = [DiscreteMeasure(μ) for μ in measures]
    η_kw = η === nothing ? (;) : (; η=η)

    if save_it
        iterations = Matrix{Float64}[]
        callback = (i, ϕ) -> (i % 20 == 1) && push!(iterations, copy(ϕ))
        bar = sw_barycenter(measures; η_kw..., callback=callback, kwargs...)
        return iterations, bar
    end

    return sw_barycenter(measures; η_kw..., kwargs...)
end

"""
    SWk_means(measures, k; M_SOT=1000, kwargs...)

!!! warning "Deprecated"
    Use [`sw_kmeans`](@ref) (the keyword `M_SOT` is now `M`).
"""
function SWk_means(measures::AbstractVector{<:DiscreteMeasure}, k::Integer; M_SOT::Integer=1000, kwargs...)
    Base.depwarn("`SWk_means` is deprecated, use `sw_kmeans` instead.", :SWk_means)
    r = sw_kmeans(measures, k; M=M_SOT, kwargs...)
    return r.assignments, r.centroids
end
