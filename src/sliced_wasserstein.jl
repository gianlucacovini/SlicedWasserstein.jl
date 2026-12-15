
"""
    sliced_wasserstein(μ, ν; M=1000, cost=(x, y) -> (x - y)^2, rng=Random.default_rng())

Monte Carlo estimate of the sliced optimal transport cost between two discrete measures `μ` and `ν`:
the average, over `M` random directions `θ`, of the 1D optimal transport cost between the projections of `μ` and `ν` onto `θ`.

With the default quadratic cost this is the squared sliced Wasserstein distance `SW₂²(μ, ν)`;
with `cost=(x, y) -> abs(x - y)^p` it is `SW_p^p(μ, ν)`. Take the `p`-th root to get the distance.

The result does not depend on the number of threads.

# Arguments
- `μ::DiscreteMeasure`: First discrete measure in `ℝ^d`.
- `ν::DiscreteMeasure`: Second discrete measure in `ℝ^d`.
- `M::Integer=1000`: Number of random projections to use.
- `cost::Function=(x, y) -> (x - y)^2`: Cost function to use in 1D optimal transport.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator to use.

# Returns
- The estimated sliced optimal transport cost between `μ` and `ν` (a floating-point number).
"""
function sliced_wasserstein(
    μ::DiscreteMeasure,
    ν::DiscreteMeasure;
    M::Integer=1000,
    cost::F=_sqdist,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer, Nothing}=nothing
    ) where {F}
    (sum(μ.w) ≈ sum(ν.w)) || throw(ArgumentError("Different total masses"))
    dimension(μ) == dimension(ν) || throw(ArgumentError("μ and ν must have the same dimension"))
    M > 0 || throw(ArgumentError("M must be > 0"))

    local_rng = _resolve_rng(rng, seed, :sliced_wasserstein)
    T = _float_type(μ, ν)
    Z = sample_directions(M, dimension(μ); rng=local_rng, T=T)

    return _sw_pairwise((μ,), (ν,), Z, cost)[1, 1]
end

"""
    _sw_pairwise(A, B, Z, cost)

Matrix `D` of the sliced costs `D[a, b]` between every measure of `A` and every measure of `B`,
all computed with the same directions (the columns of `Z`).
Each measure is projected and sorted once per direction.
"""
function _sw_pairwise(A, B, Z::AbstractMatrix, cost::F) where {F}
    T = promote_type(_float_type(A), _float_type(B))
    M = size(Z, 2)

    # bound the memory of the projections of one chunk (≈ 2^22 numbers)
    npoints = sum(length, A) + sum(length, B)
    chunksize = clamp(2^22 ÷ npoints, 1, 32)

    parts = _chunked_map(Matrix{T}, M; chunksize=chunksize) do r
        _sw_pairwise_chunk(A, B, view(Z, :, r), cost, T)
    end

    D = parts[1]
    for c in 2:length(parts)
        D .+= parts[c]
    end

    return D ./ M
end

# Projections of `μ` on the directions `Zr`, each column sorted, with the matching weights.
# For uniform weights the weights do not need to be permuted.
struct _SortedSlices{T}
    x::Matrix{T}          # n × k sorted projections
    w::Matrix{T}          # n × k weights in sorted order (unused if uniform)
    uniform::Bool
end

function _sorted_slices(μ::DiscreteMeasure, Zr::AbstractMatrix, ::Type{T}) where {T}
    n = length(μ)
    k = size(Zr, 2)

    P = Matrix{T}(undef, n, k)
    mul!(P, transpose(μ.X), Zr)

    uniform = allequal(μ.w)
    W = Matrix{T}(undef, uniform ? 0 : n, uniform ? 0 : k)

    if uniform
        for c in 1:k
            sort!(view(P, :, c))
        end
    else
        p = Vector{Int}(undef, n)
        tmp = Vector{T}(undef, n)
        for c in 1:k
            col = view(P, :, c)
            sortperm!(p, col)
            tmp .= view(col, p)
            col .= tmp
            view(W, :, c) .= view(μ.w, p)
        end
    end

    return _SortedSlices{T}(P, W, uniform)
end

function _sw_pairwise_chunk(A, B, Zr, cost::F, ::Type{T}) where {F, T}
    SA = [_sorted_slices(μ, Zr, T) for μ in A]
    SB = [_sorted_slices(ν, Zr, T) for ν in B]

    D = zeros(T, length(A), length(B))

    for (ib, ν) in enumerate(B), (ia, μ) in enumerate(A)
        D[ia, ib] = _sliced_cost_sorted(SA[ia], μ.w, SB[ib], ν.w, cost, T)
    end

    return D
end

# Sum over the directions of a chunk of the 1D costs between pre-sorted slices.
function _sliced_cost_sorted(sa::_SortedSlices, wa, sb::_SortedSlices, wb, cost::F, ::Type{T}) where {F, T}
    n = size(sa.x, 1)
    m = size(sb.x, 1)
    s = zero(T)

    if sa.uniform && sb.uniform && n == m && wa[1] == wb[1]
        # Equal sizes and weights: the i-th point goes to the i-th point.
        t = T(wa[1])
        @inbounds for c in axes(sa.x, 2)
            for i in 1:n
                s += t * T(cost(sa.x[i, c], sb.x[i, c]))
            end
        end
    else
        @inbounds for c in axes(sa.x, 2)
            x = view(sa.x, :, c)
            y = view(sb.x, :, c)
            a = sa.uniform ? wa : view(sa.w, :, c)
            b = sb.uniform ? wb : view(sb.w, :, c)
            s = _ot1d_fold(s, a, Base.OneTo(n), b, Base.OneTo(m)) do i, j, t
                T(t * cost(x[i], y[j]))
            end
        end
    end

    return s
end
