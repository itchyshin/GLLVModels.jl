struct _RTemporalNormalRNG <: AbstractRNG
    stream::_RUniformStream
end

Random.randn(rng::_RTemporalNormalRNG, n::Int) = [_r_normal!(rng.stream) for _ in 1:n]

function _r_temporal_sample_index!(stream::_RUniformStream, limit::Int)
    # R's rejection sampler consumes 16 bits at a time, including a final
    # word when the needed bit count is a multiple of 16.
    bits = 8 * sizeof(Int) - leading_zeros(limit - 1)
    mask = (1 << bits) - 1
    while true
        bits_drawn = 0
        for _ in 0:16:bits
            bits_drawn = (bits_drawn << 16) | floor(Int, 65536 * _r_uniform!(stream))
        end
        index = (bits_drawn & mask) + 1
        index <= limit && return index
    end
end

function _r_temporal_bootstrap_seeds(seed::Int, n::Int)
    stream = _RUniformStream(seed)
    population = Int(typemax(Int32))
    draws = Vector{Int}(undef, n)
    if n <= population ÷ 2
        # sample.int uses a hash of the accepted positions for a sparse
        # sample from this population.
        seen = Set{Int}()
        for i in eachindex(draws)
            value = _r_temporal_sample_index!(stream, population)
            while value in seen
                value = _r_temporal_sample_index!(stream, population)
            end
            push!(seen, value)
            draws[i] = value
        end
    else
        # The dense sample moves the last remaining value into the sampled slot.
        # Store only changed slots rather than materializing the population.
        swaps = Dict{Int,Int}()
        for i in eachindex(draws)
            remaining = population - i + 1
            slot = _r_temporal_sample_index!(stream, remaining)
            draws[i] = get(swaps, slot, slot)
            swaps[slot] = get(swaps, remaining, remaining)
        end
    end
    return draws
end
