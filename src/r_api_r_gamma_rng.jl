# Ahrens and Dieter (1974 and 1982), Gamma algorithms GS and GD.
# The explicit seeded view follows the precision tier tested against R 4.5.3.
# See docs/dev-log/decisions/2026-12-27-gllvm-r-gamma-stream.md.
function _r_small_gamma!(stream, shape)
    area = 1 + shape / exp(1.0)
    while true
        u = _r_uniform!(stream) * area
        if u < 1
            x = exp(log(u) / shape)
            _r_exponential!(stream) >= x && return x
        else
            x = -log((area - u) / shape)
            _r_exponential!(stream) >= (1 - shape) * log(x) && return x
        end
    end
end

const _R_GAMMA_CENTER = (0.0, 0.04166669, 0.02083148, 0.00801191, 0.00144121,
                   -0.00007388, 0.00024511, 0.0002424)
const _R_GAMMA_SHIFT = (0.0, 0.3333333, -0.250003, 0.2000062, -0.1662921,
                  0.1423657, -0.1367177, 0.1233795)
function _r_gamma_log_ratio(t, root, center)
    v = t / (2 * root)
    if abs(v) <= 1/4
        return center + (t^2 / 2) * evalpoly(v, _R_GAMMA_SHIFT)
    end
    return center + 2 * root^2 * (log1p(v) - v + v^2 / 2)
end

function _r_large_gamma!(stream, shape, scale)
    root = sqrt(shape - 0.5)
    normal = _r_normal!(stream)
    shifted = root + normal / 2
    normal >= 0 && return scale * shifted^2
    u = _r_uniform!(stream)
    (5.656854 - 12 * root) * u <= normal^3 && return scale * shifted^2
    center = evalpoly(inv(shape), _R_GAMMA_CENTER)
    if shifted > 0 && log1p(-u) <= _r_gamma_log_ratio(normal, root, center)
        return scale * shifted^2
    end
    location, width, norm = if shape <= 3.686
        0.463 + root + 0.178 * (shape - 0.5), 1.235, 0.195/root - 0.079 + 0.16*root
    elseif shape <= 13.022
        1.654 + 0.0076 * (shape - 0.5), 1.68/root + 0.275, 0.062/root + 0.024
    else
        1.77, 0.75, 0.1515/root
    end
    while true
        e = _r_exponential!(stream)
        s = 2 * _r_uniform!(stream) - 1
        t = location + width * copysign(e, s)
        t >= -0.71874483771719 || continue
        q = _r_gamma_log_ratio(t, root, center)
        q > 0 || continue
        if log(norm * abs(s)) <= log(expm1(q)) + e - t^2/2
            x = root + t/2
            return (scale * x) * x
        end
    end
end

function _r_gamma!(stream, shape, scale)
    isfinite(shape) && isfinite(scale) && shape >= 0 && scale >= 0 ||
        throw(ArgumentError("Gamma parameters must be finite and nonnegative."))
    (iszero(shape) || iszero(scale)) && return 0.0
    return shape < 1 ? scale * _r_small_gamma!(stream, shape) : _r_large_gamma!(stream, shape, scale)
end

function _r_negative_binomial!(stream, mean, size)
    isfinite(mean) && isfinite(size) && mean >= 0 && size > 0 ||
        throw(ArgumentError("Negative-binomial means must be finite and nonnegative, with a positive finite size."))
    iszero(mean) && return 0.0
    return _r_poisson!(stream, _r_gamma!(stream, size, mean / size))
end
