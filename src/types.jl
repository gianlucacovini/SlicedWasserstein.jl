import Base: convert, show, sort, summary
import Statistics: mean

"""
    DiscreteMeasure(X, w; normalize=true)
    DiscreteMeasure(X)

A discrete measure supported on a finite set of points.

# Representation
- `X::Matrix{T}`: a `d × n` matrix where each column represents a point in `ℝ^d`.
- `w::Vector{T}`: a vector of length `n` representing the weights associated with each point.
- `T<:Real`: the numeric type of the points and weights. The outer constructors always
  produce a floating-point type (e.g. integer inputs give `Float64`).
- When `w` is provided, weights are normalized to sum to 1 by default; set `normalize=false` to disable. When `w` is omitted, uniform weights are used (already normalized).

# Examples
```julia
X = [0.0 1.0 2.0;
     0.0 0.0 0.0]
w = [1.0, 1.0, 2.0]
μ = DiscreteMeasure(X, w)  # creates a discrete measure with normalized weights
μ_uniform = DiscreteMeasure(X)  # creates a discrete measure with uniform weights
```
"""
struct DiscreteMeasure{T<:Real}
    X::Matrix{T}
    w::Vector{T}

    function DiscreteMeasure{T}(X::AbstractMatrix, w::AbstractVector; normalize::Bool=true) where {T<:Real}
        (size(X, 2) ≥ 1) || throw(ArgumentError("The measure must contain at least one point"))
        (size(X, 2) == length(w)) || throw(ArgumentError("The number of points must be the same as the number of weights w"))
        all(isfinite, w) || throw(ArgumentError("Weights must be finite"))
        all(≥(0), w) || throw(ArgumentError("Weights must be nonnegative"))

        Xc = Matrix{T}(X)
        wc = Vector{T}(w)

        if normalize
            s = sum(wc)
            (s > 0) || throw(ArgumentError("The sum of the weights must be positive"))
            wc ./= s
        end

        return new(Xc, wc)
    end
end

function DiscreteMeasure(X::AbstractMatrix{TX}, w::AbstractVector{TW}; normalize::Bool=true) where {TX<:Real, TW<:Real}
    T = float(promote_type(TX, TW))
    return DiscreteMeasure{T}(X, w; normalize=normalize)
end

function DiscreteMeasure(X::AbstractMatrix{T}) where {T <: Real}
    S = float(T)
    n = size(X, 2)
    return DiscreteMeasure{S}(X, fill(one(S)/n, n); normalize=false)
end

function DiscreteMeasure(X::AbstractVector{TX}, w::AbstractVector{TW}; normalize::Bool=true) where {TX <: Real, TW <: Real}
    X_mat = reshape(X, 1, :)
    return DiscreteMeasure(X_mat, w; normalize=normalize)
end

function DiscreteMeasure(X::AbstractMatrix{TX}, w::AbstractMatrix{TW}; normalize::Bool=true) where {TX <: Real, TW <: Real }
    ((size(w, 1) == 1) || (size(w, 2) == 1)) || throw(ArgumentError("The set of weights w must be a 1dim"))

    w_vec = vec(w)
    return DiscreteMeasure(X, w_vec; normalize=normalize)
end

function DiscreteMeasure(X::AbstractVector{T}) where {T <: Real}
    return DiscreteMeasure(reshape(X, 1, :))
end

DiscreteMeasure(μ::DiscreteMeasure) = μ

function convert(::Type{DiscreteMeasure{T}}, μ::DiscreteMeasure) where {T <: Real}
    return DiscreteMeasure{T}(μ.X, μ.w; normalize=false)
end

# A measure behaves as a scalar under broadcasting, e.g. `sliced_wasserstein.(μ, measures)`
Base.broadcastable(μ::DiscreteMeasure) = Ref(μ)

"""
    length(μ::DiscreteMeasure)

Number of support points of `μ`.
"""
Base.length(μ::DiscreteMeasure) = size(μ.X, 2)

"""
    dimension(μ::DiscreteMeasure)

Dimension `d` of the space `ℝ^d` where `μ` is supported.
"""
dimension(μ::DiscreteMeasure) = size(μ.X, 1)

"""
    support(μ::DiscreteMeasure)

The `d × n` matrix of support points of `μ` (one point per column).
"""
support(μ::DiscreteMeasure) = μ.X

"""
    total_mass(μ::DiscreteMeasure)

Total mass `sum(μ.w)` of `μ`.
"""
total_mass(μ::DiscreteMeasure) = sum(μ.w)

round3(x) = round(x; digits=3)

# compact, one-line form (used e.g. when printing a vector of measures)
function show(io::IO, μ::DiscreteMeasure)
    print(io, "DiscreteMeasure($(dimension(μ))D, n=$(length(μ)))")
end

# full form (REPL `display`)
function show(io::IO, ::MIME"text/plain", μ::DiscreteMeasure)
    n = length(μ)
    println(io, "DiscreteMeasure($(dimension(μ))D, n=$n)")

    # :limit=true means "summarize/truncate"
    limit = get(io, :limit, true)

    if !limit || n ≤ 10
        iofull = IOContext(io, :limit => false)
        print(io, "  X = ")
        show(iofull, "text/plain", round3.(μ.X))
        println(io)
        print(io, "  w = ")
        show(iofull, "text/plain", round3.(μ.w'))
    else
        println(io, "  support size: ", dimension(μ), " × ", n)
        print(io, "  weights: min=$(round3(minimum(μ.w))), max=$(round3(maximum(μ.w)))")
    end
end

"""
    print_full([io,] μ)
    print_full([io,] μs)

Print a `DiscreteMeasure` (or a vector of them) without truncating the support.
"""
print_full(μ::DiscreteMeasure) = print_full(stdout, μ)
function print_full(io::IO, μ::DiscreteMeasure)
    show(IOContext(io, :limit => false), MIME"text/plain"(), μ)
    println(io)
end

function print_full(io::IO, μs::AbstractVector{<:DiscreteMeasure})
    for (k, μ) in pairs(μs)
        k == firstindex(μs) || println(io)
        println(io, "[$k]")
        print_full(io, μ)
    end
end

print_full(μs::AbstractVector{<:DiscreteMeasure}) = print_full(stdout, μs)


"""
    sort_1d(μ::DiscreteMeasure)

Sorts a 1-dimensional discrete measure `μ` in ascending order of its support points.
Returns a tuple `(μ_sorted, p)` where `μ_sorted` is the sorted discrete measure and `p` is the permutation vector such that `μ_sorted.X = μ.X[:, p]`.
"""
function sort_1d(μ::DiscreteMeasure{T}) where {T}
    (dimension(μ) == 1) || throw(ArgumentError("μ must be 1-dim"))

    p = sortperm(vec(μ.X))
    return DiscreteMeasure{T}(μ.X[:, p], μ.w[p]; normalize=false), p
end

"""
    mean(μ::DiscreteMeasure)

Computes the weighted mean of the discrete measure `μ`.
"""
mean(μ::DiscreteMeasure) = μ.X * μ.w

# Sorted support and normalized weights of a 1D measure, with repeated points merged
# (used by the conversions to other packages' 1D distributions).
function _merged_support_1d(μ::DiscreteMeasure{T}) where {T}
    (dimension(μ) == 1) || throw(ArgumentError("μ must be 1-dim"))

    p = sortperm(vec(μ.X))
    xs = T[]
    ws = T[]
    for i in p
        if !isempty(xs) && μ.X[1, i] == xs[end]
            ws[end] += μ.w[i]
        else
            push!(xs, μ.X[1, i])
            push!(ws, μ.w[i])
        end
    end

    return xs, ws ./ sum(ws)
end
