# Inversion and BTPE from Kachitvichyanukul and Schmeiser (1988,
# doi:10.1145/42372.42381), with the R 4.5.3 stream conventions.
function _r_small_binomial!(stream, trials, p, q)
    probability_ratio = p / q
    recurrence = (trials + 1) * probability_ratio
    first_mass = q^trials
    while true
        remaining = _r_uniform!(stream)
        mass = first_mass
        for count in 0:min(trials, 111)
            remaining < mass && return count
            remaining -= mass
            mass *= recurrence / (count + 1) - probability_ratio
        end
    end
end

# The final BTPE test in this version of R adds the candidate's
# Stirling terms. Its threshold is the log mass ratio plus twice
# those terms. Keep this version detail local to the seeded rule.
function _r_btpe_stirling(x)
    inverse = inv(Float64(x))
    return inverse * evalpoly(inverse^2, (1/12, -1/360, 1/1260, -1/1680, 1/1188))
end

function _r_btpe_accept(count, mode, weight, variance, law)
    distance = abs(count - mode)
    log_weight = log(weight)
    if 20 < distance < variance / 2 - 1
        # The pinned runtime forms -distance^2 in a signed 32-bit
        # integer before division. Widely separated counts can wrap.
        signed_distance = Int32(distance)
        normal_bound = Float64(-signed_distance * signed_distance) / (2 * variance)
        error_bound = distance / variance *
                      ((distance * (distance / 3 + 0.625) + 1/6) / variance + 0.5)
        log_weight < normal_bound - error_bound && return true
        log_weight > normal_bound + error_bound && return false
        correction = 2 * (_r_btpe_stirling(count + 1) + _r_btpe_stirling(law.n - count + 1))
        return log_weight <= logpdf(law, count) - logpdf(law, mode) + correction
    end
    return log_weight <= logpdf(law, count) - logpdf(law, mode)
end

function _r_btpe_binomial!(stream, trials, p, q, mean)
    variance = mean * q
    mode_center = mean + p
    mode = floor(Int, mode_center)
    center = mode + 0.5
    half_width = floor(2.195 * sqrt(variance) - 4.6 * q) + 0.5
    left, right = center - half_width, center + half_width
    height = 0.134 + 20.5 / (15.3 + mode)
    left_shape = (mode_center - left) / (mode_center - left * p)
    right_shape = (right - mode_center) / (right * q)
    left_rate = left_shape * (1 + left_shape / 2)
    right_rate = right_shape * (1 + right_shape / 2)
    triangle_area = half_width
    center_area = triangle_area + 2 * half_width * height
    left_area = center_area + height / left_rate
    envelope_area = left_area + height / right_rate
    law = Binomial(trials, p)

    while true
        area = _r_uniform!(stream) * envelope_area
        height_fraction = _r_uniform!(stream)
        if area <= triangle_area
            return trunc(Int, center - half_width * height_fraction + area)
        end
        point, weight = if area <= center_area
            x = left + (area - triangle_area) / height
            w = height_fraction * height + 1 - abs(center - x) / half_width
            0 < w <= 1 || continue
            x, w
        elseif area <= left_area
            left + log(height_fraction) / left_rate,
                height_fraction * (area - center_area) * left_rate
        else
            right - log(height_fraction) / right_rate,
                height_fraction * (area - left_area) * right_rate
        end
        count = trunc(Int, point)
        0 <= count <= trials || continue
        _r_btpe_accept(count, mode, weight, variance, law) && return count
    end
end

function _r_binomial!(stream, trials::Int, probability::Float64)
    trials >= 0 && 0 <= probability <= 1 ||
        throw(ArgumentError("Binomial trials must be nonnegative and probabilities must be in [0, 1]."))
    (iszero(trials) || iszero(probability)) && return 0
    isone(probability) && return trials
    trials >= typemax(Int32) &&
        return Int(Distributions.cquantile(Binomial(trials, probability), _r_uniform!(stream)))
    p = min(probability, 1 - probability)
    q = 1 - p
    mean = trials * p
    count = mean < 30 ? _r_small_binomial!(stream, trials, p, q) :
                        _r_btpe_binomial!(stream, trials, p, q, mean)
    return probability > 0.5 ? trials - count : count
end
