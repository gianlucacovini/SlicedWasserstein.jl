
"""
    OT1dResult{T<:Real}

Result returned by [`ot1d`](@ref).

# Fields
- `cost`: optimal transport cost, or `nothing` if not requested.
- `I`: source indices of each transported edge, or `nothing`.
- `J`: target indices of each transported edge, or `nothing`.
- `Tm`: transported masses per edge, or `nothing`.
"""
struct OT1dResult{T<:Real}
    cost::Union{T, Nothing}
    I::Union{Vector{Int}, Nothing}
    J::Union{Vector{Int}, Nothing}
    Tm::Union{Vector{T}, Nothing}

    # Explicit inner constructor: the default `OT1dResult(cost, I, J, Tm)` cannot
    # infer `T` when both `cost` and `Tm` are `nothing`.
    OT1dResult{T}(cost, I, J, Tm) where {T<:Real} = new{T}(cost, I, J, Tm)
end

"""
    _ot1d_fold(f, init, a, px, b, py)

Merge step of 1D optimal transport (north-west corner rule on sorted supports).
The weights `a`, `b` are visited in the order given by the sorting permutations `px`, `py`.
Calls `f(i, j, t)` for every transported edge (`t` mass from point `i` to point `j`,
original indices) and returns `init` plus the sum of the results.
"""
@inline function _ot1d_fold(f::F, init::T, a, px, b, py) where {F, T}
    n = length(px)
    m = length(py)
    s = init

    i = 1
    j = 1
    @inbounds ai = convert(T, a[px[1]])
    @inbounds bj = convert(T, b[py[1]])

    @inbounds while (i ≤ n) && (j ≤ m)
        t = min(ai, bj)
        s += f(px[i], py[j], t)

        ai -= t
        bj -= t

        # Subtracting the minimum exhausts at least one of the two weights exactly.
        if iszero(ai)
            i += 1
            i ≤ n && (ai = convert(T, a[px[i]]))
        end

        if iszero(bj)
            j += 1
            j ≤ m && (bj = convert(T, b[py[j]]))
        end
    end

    return s
end

"""
    ot1d(μ, ν; cost=(x,y)->(x-y)^2, compute_cost=true, compute_edge=false)

Compute the optimal transport between 1-dimensional discrete measures `μ` and `ν`.

Returns an `OT1dResult` whose fields are `nothing` when not requested.
The edge-list fields `I`, `J`, `Tm` represent the transport plan: `Tm[k]` mass is moved
from support point `I[k]` of `μ` to support point `J[k]` of `ν`.

The plan computed is the monotone (sorted) coupling, which is optimal for every cost
`c(x,y) = h(x-y)` with `h` convex, e.g. `|x-y|^p` with `p ≥ 1`.

# Arguments
- `μ::DiscreteMeasure`: Source 1-dimensional measure.
- `ν::DiscreteMeasure`: Target 1-dimensional measure.
- `cost::F`: Cost function (default: squared distance).
- `compute_cost::Bool=true`: Compute the optimal transport cost.
- `compute_edge::Bool=false`: Compute the transport plan as an edge list.

# Returns
An `OT1dResult{T}` with:
- `cost`: optimal transport cost, or `nothing`.
- `I`, `J`: source/target indices of each transported edge, or `nothing`.
- `Tm`: transported masses per edge, or `nothing`.
"""
function ot1d(μ::DiscreteMeasure, ν::DiscreteMeasure;
              cost::F=_sqdist,
              compute_cost::Bool=true,
              compute_edge::Bool=false) where {F}
    ((dimension(μ) == 1) && (dimension(ν) == 1)) || throw(ArgumentError("μ and ν must be 1-dim"))
    (sum(μ.w) ≈ sum(ν.w)) || throw(ArgumentError("Different total masses"))
    (compute_cost || compute_edge) || throw(ArgumentError("At least one of compute_cost, compute_edge must be true"))

    n = length(μ)
    m = length(ν)

    x = vec(μ.X)
    y = vec(ν.X)
    px = sortperm(x)
    py = sortperm(y)

    S = _float_type(μ, ν)

    I_vec = Vector{Int}()
    J_vec = Vector{Int}()
    Tm_vec = Vector{S}()
    if compute_edge
        sizehint!(I_vec, n + m)
        sizehint!(J_vec, n + m)
        sizehint!(Tm_vec, n + m)
    end

    s = _ot1d_fold(zero(S), μ.w, px, ν.w, py) do i, j, t
        if compute_edge
            push!(I_vec, i)
            push!(J_vec, j)
            push!(Tm_vec, t)
        end
        compute_cost ? S(t * cost(x[i], y[j])) : zero(S)
    end

    return OT1dResult{S}(
        compute_cost ? s : nothing,
        compute_edge ? I_vec : nothing,
        compute_edge ? J_vec : nothing,
        compute_edge ? Tm_vec : nothing,
    )
end
