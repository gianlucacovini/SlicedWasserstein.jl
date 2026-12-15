
# Default cost of the package: squared distance.
_sqdist(x, y) = abs2(x - y)

# Returns `rng`, or a `Xoshiro(seed)` (with a deprecation warning) when `seed` is given.
function _resolve_rng(rng::AbstractRNG, seed::Union{Integer, Nothing}, fname::Symbol)
    seed === nothing && return rng
    Base.depwarn("The `seed` keyword is deprecated, pass `rng=Xoshiro(seed)` instead.", fname)
    return Xoshiro(seed)
end

# Element type used for the computations between the measures of the collection `μs`.
_float_type(μs) = mapreduce(μ -> float(promote_type(eltype(μ.X), eltype(μ.w))), promote_type, μs)
_float_type(μ::DiscreteMeasure, ν::DiscreteMeasure) = _float_type((μ, ν))

"""
    _chunked_map(f, R, M; chunksize)

Apply `f` to the consecutive chunks `1:chunksize`, `chunksize+1:2chunksize`, ... of `1:M`,
in parallel tasks, and return the results (of type `R`) in chunk order.
The chunks do not depend on the number of threads, so neither does the result.
"""
function _chunked_map(f::F, ::Type{R}, M::Integer; chunksize::Integer=32) where {F, R}
    ranges = [i:min(i + chunksize - 1, M) for i in 1:chunksize:M]
    out = Vector{R}(undef, length(ranges))

    if Threads.nthreads() == 1 || length(ranges) == 1
        for (c, r) in enumerate(ranges)
            out[c] = f(r)
        end
    else
        @sync for (c, r) in enumerate(ranges)
            Threads.@spawn out[c] = f(r)
        end
    end

    return out
end
