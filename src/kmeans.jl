
"""
    sw_kmeans(measures, k; itmax=50, M=1000, M_bary=500, itmax_bary=100, tol_bary=1e-4, rng=Random.default_rng())

Performs k-means clustering of the input discrete measures using the Sliced Wasserstein distance (quadratic cost).

Initialization is k-means++-style. At every iteration all the distances between measures and centroids are computed with the same `M` random directions, so each measure is projected and sorted only once per direction and all comparisons are affected by the same Monte Carlo error.
Empty clusters are refilled with the measure farthest from its own centroid.

# Arguments
- `measures::AbstractVector{<:DiscreteMeasure}`: Vector of discrete measures to cluster (all in the same dimension and with the same total mass).
- `k::Integer`: Number of clusters.
- `itmax::Integer=50`: Maximum number of k-means iterations.
- `M::Integer=1000`: Number of random projections for the distance computations.
- `M_bary::Integer=500`: Number of random projections for barycenter computation.
- `itmax_bary::Integer=100`: Maximum number of iterations for barycenter computation.
- `tol_bary::Real=1e-4`: Tolerance for barycenter computation.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.

# Returns
A named tuple with fields
- `assignments::Vector{Int}`: cluster of each measure;
- `centroids::Vector{DiscreteMeasure}`: cluster centroids (barycenters);
- `cost`: sum of the squared sliced Wasserstein distances to the returned centroids, using the directions from the last assignment step;
- `iterations::Int`: number of iterations performed;
- `converged::Bool`: whether the assignments stabilized, including the reassignment of empty clusters.

It can be destructured as `assignments, centroids = sw_kmeans(measures, k)`.
"""
function sw_kmeans(
    measures::AbstractVector{<:DiscreteMeasure},
    k::Integer;
    itmax::Integer=50,
    M::Integer=1000,
    M_bary::Integer=500,
    itmax_bary::Integer=100,
    tol_bary::Real=1e-4,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer, Nothing}=nothing
    )

    n_meas = length(measures)

    (k ≤ n_meas) || throw(ArgumentError("The number of clusters must be smaller or equal than the number of measures"))
    (k ≥ 1) || throw(ArgumentError("The number of clusters must be at least 1"))
    (itmax ≥ 1) || throw(ArgumentError("The maximum number of iterations must be at least 1"))
    (M ≥ 1) || throw(ArgumentError("M must be ≥ 1"))

    d = dimension(first(measures))
    all(μ -> dimension(μ) == d, measures) || throw(ArgumentError("All measures must have the same dimension"))
    mass = sum(first(measures).w)
    all(μ -> sum(μ.w) ≈ mass, measures) || throw(ArgumentError("All measures must have the same total mass"))

    local_rng = _resolve_rng(rng, seed, :sw_kmeans)
    T = _float_type(measures)

    # Warm-initialize (k-means++), with one set of directions for all the comparisons
    Z = sample_directions(M, d; rng=local_rng, T=T)
    centroids = Vector{DiscreteMeasure{T}}(undef, k)
    sampled = falses(n_meas)

    idx = rand(local_rng, 1:n_meas)
    centroids[1] = convert(DiscreteMeasure{T}, measures[idx])
    sampled[idx] = true
    dist = _sw_pairwise(measures, (centroids[1],), Z, _sqdist)[:, 1]

    for i in 2:k
        dist[sampled] .= 0
        if sum(dist) > 0
            idx = sample(local_rng, 1:n_meas, Weights(dist))
        else # all the remaining measures coincide with a centroid
            idx = rand(local_rng, findall(!, sampled))
        end
        centroids[i] = convert(DiscreteMeasure{T}, measures[idx])
        sampled[idx] = true

        dist .= min.(dist, view(_sw_pairwise(measures, (centroids[i],), Z, _sqdist), :, 1))
    end

    # Lloyd iterations
    assignments = zeros(Int, n_meas)
    previous = similar(assignments)
    counts = zeros(Int, k)
    cost = zero(T)
    iterations = 0
    converged = false

    for it in 1:itmax
        iterations = it
        copyto!(previous, assignments)
        fill!(counts, 0)

        # Assign measures
        Z = sample_directions(M, d; rng=local_rng, T=T)
        D = _sw_pairwise(measures, centroids, Z, _sqdist)

        for i in 1:n_meas
            j = argmin(view(D, i, :))
            assignments[i] = j
            counts[j] += 1
        end

        # Fill empty clusters with the worst assignment from a cluster that can spare it.
        for c in 1:k
            counts[c] == 0 || continue

            worst_dist = -Inf
            worst_idx = 0
            for j in 1:n_meas
                counts[assignments[j]] > 1 || continue
                if D[j, assignments[j]] > worst_dist
                    worst_dist = D[j, assignments[j]]
                    worst_idx = j
                end
            end

            worst_idx == 0 && continue
            counts[assignments[worst_idx]] -= 1
            counts[c] = 1
            assignments[worst_idx] = c
        end

        if assignments == previous
            cost = sum(D[i, assignments[i]] for i in 1:n_meas)
            converged = true
            break
        end

        # Update centroids
        for j in 1:k
            centroids[j] = sw_barycenter(measures[assignments .== j];
                rng=local_rng, M=M_bary, itmax=itmax_bary, tol=tol_bary, normalize=false)
        end
    end

    if !converged
        # The last iteration updated the centroids after computing D.
        for j in 1:k
            cluster = measures[assignments .== j]
            cost += sum(_sw_pairwise(cluster, (centroids[j],), Z, _sqdist))
        end
    end

    return (assignments=assignments, centroids=centroids, cost=cost, iterations=iterations, converged=converged)
end
