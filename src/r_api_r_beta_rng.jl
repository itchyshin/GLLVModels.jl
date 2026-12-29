# Cheng's BB and BC envelope-rejection algorithms with the R 4.5.3
# thresholds and stream order. See the Beta stream provenance note.
function _r_beta!(stream, first_shape::Float64, second_shape::Float64)
    lo, hi = minmax(first_shape, second_shape)
    # The bridge passes finite positive shapes, barring underflow to zero.
    if iszero(lo)
        iszero(hi) && return Float64(_r_uniform!(stream) >= 0.5)
        return Float64(first_shape > second_shape)
    end
    sum_shape = lo + hi
    if lo <= 1
        logit_scale = inv(lo)
        gap = 1 + hi - lo
        lower_cut = gap * (0.0138889 + 0.0416667 * lo) / (hi * logit_scale - 0.777778)
        upper_cut = 0.25 + (0.5 + 0.25 / gap) * lo
        while true
            u = _r_uniform!(stream)
            v = _r_uniform!(stream)
            uv = u * v
            product = u < 0.5 ? u * uv : u * u * v
            if u < 0.5
                0.25 * v + product - uv >= lower_cut && continue
            elseif product > 0.25 && product >= upper_cut
                continue
            end
            log_odds = logit_scale * log(u / (1 - u))
            proposal = min(hi * exp(log_odds), floatmax(Float64))
            easy_accept = u >= 0.5 && product <= 0.25
            if easy_accept || sum_shape * (log(sum_shape / (lo + proposal)) + log_odds) - 1.3862944 >= log(product)
                return (first_shape == lo ? lo : proposal) / (lo + proposal)
            end
        end
    end

    logit_scale = sqrt((sum_shape - 2) / (2 * lo * hi - sum_shape))
    envelope = lo + inv(logit_scale)
    while true
        u = _r_uniform!(stream)
        v = _r_uniform!(stream)
        log_odds = logit_scale * log(u / (1 - u))
        proposal = min(lo * exp(log_odds), floatmax(Float64))
        product = u * u * v
        log_weight = envelope * log_odds - 1.3862944
        squeeze = lo + log_weight - proposal
        if squeeze + 2.609438 >= 5 * product || squeeze > log(product) ||
           log_weight + sum_shape * log(sum_shape / (hi + proposal)) >= log(product)
            return (first_shape == lo ? proposal : hi) / (hi + proposal)
        end
    end
end
