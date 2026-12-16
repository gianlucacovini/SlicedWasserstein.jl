
"""
    sw_gradient(μ, ν; M=1000, rng=Random.default_rng())

Compute the gradient of the Sliced Optimal Transport quadratic cost `SW₂²(μ, ν)` between two discrete measures `μ` and `ν` with respect to the support points of `μ`.

The result does not depend on the number of threads.

# Arguments
- `μ::DiscreteMeasure`: First discrete measure.
- `ν::DiscreteMeasure`: Second discrete measure.
- `M::Integer=1000`: Number of random projections to use.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.
# Returns
- `∇::Matrix`: `d × n` gradient of the Sliced Optimal Transport quadratic cost with respect to the support points of `μ`.
# References
- K. Nguyen, "An Introduction to Sliced Optimal Transport", 2023, Remark 4.2
"""
function sw_gradient(
    μ::DiscreteMeasure,
    ν::DiscreteMeasure;
    M::Integer=1_000,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer, Nothing}=nothing
    )
    (dimension(μ) == dimension(ν)) || throw(ArgumentError("Dimensional mismatch between the two arguments"))
    isapprox(sum(μ.w), sum(ν.w)) || throw(ArgumentError("Different total masses"))
    M > 0 || throw(ArgumentError("M must be > 0"))

    local_rng = _resolve_rng(rng, seed, :sw_gradient)
    T = _float_type(μ, ν)
    Z = sample_directions(M, dimension(μ); rng=local_rng, T=T)

    parts = _chunked_map(Matrix{T}, M) do r
        _grad_chunk(μ, ν, view(Z, :, r), T)
    end

    ∇ = parts[1]
    for c in 2:length(parts)
        ∇ .+= parts[c]
    end

    return ∇ ./ M
end

# Gradient summed over the directions `Zr`: Σ_θ θ ∂_x W₂²(θ#μ, θ#ν), as one product `Zr * G'`
# where the column `G[:, c]` is the gradient of the 1D cost w.r.t. the projected points of `μ`.
function _grad_chunk(μ::DiscreteMeasure, ν::DiscreteMeasure, Zr::AbstractMatrix, ::Type{T}) where {T}
    n = length(μ)
    m = length(ν)
    k = size(Zr, 2)

    PX = Matrix{T}(undef, n, k)
    PY = Matrix{T}(undef, m, k)
    mul!(PX, transpose(μ.X), Zr)
    mul!(PY, transpose(ν.X), Zr)

    G = zeros(T, n, k)
    px = Vector{Int}(undef, n)
    py = Vector{Int}(undef, m)
    uniform = (n == m) && (μ.w[1] == ν.w[1]) && allequal(μ.w) && allequal(ν.w)

    for c in 1:k
        x = view(PX, :, c)
        y = view(PY, :, c)
        g = view(G, :, c)
        sortperm!(px, x)
        sortperm!(py, y)

        if uniform
            t = T(μ.w[1])
            @inbounds for i in 1:n
                g[px[i]] = 2 * t * (x[px[i]] - y[py[i]])
            end
        else
            _ot1d_fold(zero(T), μ.w, px, ν.w, py) do i, j, t
                @inbounds g[i] += 2 * t * (x[i] - y[j])
                zero(T)
            end
        end
    end

    return Zr * transpose(G)
end

"""
    sw_barycenter(measures; w=nothing, η=1.0, n_supp=nothing, n_supp_max=500, n_supp_min=1, itmax=100, tol=1e-4, M=500, rng=Random.default_rng(), normalize=true, callback=nothing)

Compute the Sliced-Wasserstein barycenter of a set of discrete measures with free support, i.e. a minimizer of `Σₖ w[k] SW₂²(·, measures[k])`, using stochastic gradient descent on the support points.

The barycenter has `n_supp` support points with uniform weights. At iteration `i` each point `ϕⱼ` moves by
`η/√i · d/(2 aⱼ) · ∇ⱼ`, where `aⱼ` is its weight and `∇ⱼ` the stochastic gradient. This scaling makes the step independent of `n_supp` and `d`: with `η = 1`, the first step moves every point (approximately) onto the barycenter of the points it is transported to.

# Arguments
- `measures::AbstractVector{<:DiscreteMeasure}`: Vector of discrete measures (all in the same dimension and with the same total mass).
- `w::Union{AbstractVector{<:Real}, Nothing}=nothing`: Weights of the measures (nonnegative, summing to 1). If `nothing`, uniform weights are used.
- `η::Real=1.0`: Step size (dimensionless, typically in `(0, 1]`).
- `n_supp::Union{Integer, Nothing}=nothing`: Number of support points of the barycenter. If `nothing`, the median number of support points of the measures is used, clamped to `[n_supp_min, n_supp_max]`.
- `n_supp_max::Integer=500`: Maximum number of support points if `n_supp` is not provided.
- `n_supp_min::Integer=1`: Minimum number of support points if `n_supp` is not provided.
- `itmax::Integer=100`: Maximum number of iterations.
- `tol::Real=1e-4`: The iterations stop when the root-mean-square displacement of the support points in one step is below `tol`.
- `M::Integer=500`: Number of random projections to use in each gradient computation.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.
- `normalize::Bool=true`: Whether to normalize the input measures to probability measures.
- `callback=nothing`: If given, `callback(i, ϕ)` is called after every iteration `i` with the current `d × n_supp` support points `ϕ` (copy `ϕ` to store it).

# Returns
- `DiscreteMeasure`: The computed Sliced-Wasserstein barycenter.

# Examples
```julia
history = Matrix{Float64}[]
bar = sw_barycenter(measures; callback=(i, ϕ) -> push!(history, copy(ϕ)))
```
"""
function sw_barycenter(
    measures::AbstractVector{<:DiscreteMeasure};
    w::Union{AbstractVector{<:Real}, Nothing}=nothing,
    η::Real=1.0,
    n_supp::Union{Integer, Nothing}=nothing,
    n_supp_max::Integer=500,
    n_supp_min::Integer=1,
    itmax::Integer = 100,
    tol::Real=1e-4,
    M::Integer=500,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer, Nothing}=nothing,
    normalize::Bool=true,
    callback=nothing
    )

    len_meas = length(measures)
    (len_meas ≥ 1) || throw(ArgumentError("The argument must contain at least one measure"))
    (1 ≤ n_supp_min ≤ n_supp_max) || throw(ArgumentError("It must hold 1 ≤ n_supp_min ≤ n_supp_max"))
    (n_supp === nothing || n_supp ≥ 1) || throw(ArgumentError("n_supp must be ≥ 1"))
    (η > 0) || throw(ArgumentError("The step size η must be positive"))

    if w === nothing
        w = fill(1.0/len_meas, len_meas)
    else
        (length(w) == len_meas) || throw(ArgumentError("The weights vector must have the same length as the measures vector"))
        all(≥(0), w) || throw(ArgumentError("The weights must be nonnegative"))
        (sum(w) ≈ 1.0) || throw(ArgumentError("The weights must sum to 1"))
    end

    local_rng = _resolve_rng(rng, seed, :sw_barycenter)

    measures = normalize ? [DiscreteMeasure(μ.X, μ.w; normalize=true) for μ in measures] : measures

    d = dimension(first(measures))
    all(μ -> dimension(μ) == d, measures) || throw(ArgumentError("All measures must have the same dimension"))
    mass = sum(first(measures).w)
    all(μ -> sum(μ.w) ≈ mass, measures) || throw(ArgumentError("All measures must have the same total mass"))

    T = _float_type(measures)

    if n_supp === nothing
        n_i = [length(μ) for μ in measures]
        n_supp = clamp(round(Int, median(n_i)), n_supp_min, n_supp_max)
    end

    # warm-start: sample n_supp points from the weighted mixture of input measures,
    # then re-center at the correct barycenter centroid (so sampling noise doesn't bias convergence)
    all_X = reduce(hcat, [μ.X for μ in measures])
    all_w_vec = reduce(vcat, [w[j] .* μ.w for (j, μ) in enumerate(measures)])
    ϕ = Matrix{T}(all_X[:, sample(local_rng, 1:length(all_w_vec), Weights(all_w_vec), n_supp; replace=true)])
    target_centroid = zeros(T, d)
    for j in 1:len_meas
        target_centroid .+= w[j] .* mean(measures[j]) ./ mass
    end
    ϕ .+= target_centroid .- vec(Statistics.mean(ϕ; dims=2))

    # SGD update, preconditioned by d/(2 aⱼ), aⱼ = mass/n_supp the weight of each point
    a = fill(T(mass/n_supp), n_supp)
    scale = d * n_supp / (2 * mass)

    gacc = zeros(T, d, n_supp)
    for i in 1:itmax
        bar = DiscreteMeasure{T}(ϕ, a; normalize=false)

        fill!(gacc, 0)
        for k in eachindex(measures)
            w[k] == 0 && continue
            gacc .+= w[k] .* sw_gradient(bar, measures[k]; M=M, rng=local_rng)
        end

        step = η / √i * scale
        ϕ .-= step .* gacc

        callback === nothing || callback(i, ϕ)

        # root-mean-square displacement of the points
        (step * sqrt(sum(abs2, gacc) / n_supp) ≤ tol) && break
    end

    return DiscreteMeasure{T}(ϕ, a; normalize=false)
end
