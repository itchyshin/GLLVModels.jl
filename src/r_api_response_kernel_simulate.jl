# R's default statistical stream in a fit-local state.
# The first 50 words are the initialization warm-up; the next is the index.
mutable struct _RUniformStream
    words::Vector{UInt32}
    next::Int
end

function _RUniformStream(seed::Int)
    words = Vector{UInt32}(undef, 624)
    word = seed % UInt32
    for _ in 1:51
        word = UInt32(69069) * word + UInt32(1)
    end
    for j in eachindex(words)
        word = UInt32(69069) * word + UInt32(1)
        words[j] = word
    end
    return _RUniformStream(words, 625)
end

function _r_uniform!(stream::_RUniformStream)
    words = stream.words
    if stream.next > length(words)
        for j in eachindex(words)
            following = words[mod1(j + 1, 624)]
            word = (words[j] & 0x80000000) | (following & 0x7fffffff)
            adjustment = isodd(word) ? 0x9908b0df : UInt32(0)
            words[j] = words[mod1(j + 397, 624)] ⊻ (word >> 1) ⊻ adjustment
        end
        stream.next = 1
    end
    word = words[stream.next]
    stream.next += 1
    word ⊻= word >> 11
    word ⊻= (word << 7) & 0x9d2c5680
    word ⊻= (word << 15) & 0xefc60000
    word ⊻= word >> 18
    return iszero(word) ? 0.5 / Float64(typemax(UInt32)) : ldexp(Float64(word), -32)
end

function _coefficient_r_uniforms(seed::Int, n::Int)
    stream = _RUniformStream(seed)
    draws = Vector{Float64}(undef, n)
    for i in eachindex(draws)
        draws[i] = _r_uniform!(stream)
    end
    return draws
end

function _r_normal!(stream::_RUniformStream)
    first = _r_uniform!(stream)
    second = _r_uniform!(stream)
    base = 1 << 27
    return quantile(Normal(), (floor(base * first) + second) / base)
end

function _coefficient_r_normals(seed, count, rng)
    seed === nothing && return randn(rng, count)
    stream = _RUniformStream(seed)
    return [_r_normal!(stream) for _ in 1:count]
end

function _coefficient_seed(seed)
    seed === nothing && return nothing
    limit = typemax(Int32)
    seed isa Real && isfinite(seed) && -limit <= trunc(seed) <= limit ||
        throw(ArgumentError("seed must be in R's signed integer range"))
    return Int(trunc(seed))
end

"""
    simulate(fit::_ResponseKernelFit, count = nothing; nsim = nothing, seed = nothing,
             newdata = nothing, condition_on_RE = false, rng = nothing)

Draw one column per replicate for an ordinary Gaussian response-coefficient
fit. The training default matches gllvmTMB's warning and conditional
fallback. Set `condition_on_RE=true` to request those draws explicitly.
With fresh data, draw around the fixed-effect predictions produced by
[`predict`](@ref). Missing rows keep their positions in every draw.

An explicit `seed` selects the pinned R Gaussian stream. Supply a Julia
`rng` instead to use that generator.

Supply the replicate count as `count` or `nsim`. Omitting both draws
one replicate.
"""
function simulate(fit::_ResponseKernelFit, count = nothing; nsim = nothing, seed = nothing,
                  newdata = nothing, condition_on_RE::Bool = false, rng = nothing, kwargs...)
    haskey(kwargs, :n) && throw(ArgumentError("use nsim for the number of simulations"))
    isempty(kwargs) || @warn "simulate ignored unsupported arguments" arguments = keys(kwargs)
    count !== nothing && nsim !== nothing &&
        throw(ArgumentError("supply the simulation count once, positionally or as nsim"))
    draws = something(nsim, count, 1)
    draws isa Real && !(draws isa Bool) && isinteger(draws) && 1 <= draws <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer"))
    seed !== nothing && rng !== nothing &&
        throw(ArgumentError("specify either seed or rng"))
    rng === nothing || rng isa AbstractRNG ||
        throw(ArgumentError("rng must be a Julia random number generator"))
    rng = something(rng, default_rng())
    r_seed = _coefficient_seed(seed)
    training = fit.training
    training === nothing && throw(ArgumentError("fit with gllvm to retain simulation data"))
    if newdata === nothing
        condition_on_RE ||
            @warn "Unconditional simulation falls back to fitted response-column effects. Use condition_on_RE = true for conditional draws."
        means = training.fitted
        masked = ismissing.(training.columns[training.measured])
    else
        fresh = predict(fit; newdata)
        means = fresh.est
        masked = ismissing.(means)
    end
    n, m = length(means), Int(draws)
    noise = reshape(_coefficient_r_normals(r_seed, Base.checked_mul(n, m), rng), n, m)
    result = means .+ fit.sigma_eps .* noise
    if any(masked)
        output = Matrix{Union{Missing,Float64}}(result)
        output[masked, :] .= missing
        return output
    end
    return Matrix{Float64}(result)
end
