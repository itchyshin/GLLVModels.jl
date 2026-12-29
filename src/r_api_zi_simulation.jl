function _zi_report_grid(fit::ZiFit, accessor)
    grid = fit.training
    grid === nothing && throw(ArgumentError(
        "$accessor requires a wide or long zero-inflated formula fit with a retained training grid."))
    return grid
end

"""
    modelframe(fit::ZiFit; format=:native)

Return the counts and response labels of a zero-inflated formula fit in
`modelmatrix(fit)` row order. A grouped binomial frame retains both count
columns. With `format = :r_table`, grouped binomial counts are returned as
a single two-column matrix and wide fits use the R model-frame names.
"""
function modelframe(fit::ZiFit; format=:native)
    grid = _zi_report_grid(fit, :modelframe)
    outcome, response = _retained_training_columns(grid.outcome_key, grid.response_column, grid.is_wide, format)
    y = vec(copy(grid.values))
    labels = repeat(grid.responses, size(grid.values, 2))
    trials = fit.family === :zi_binomial ? vec(fit.trials) : nothing
    return _retained_outcome_frame(outcome, response, y, labels, trials, format)
end

"""
    terms(fit::ZiFit; format=:native)

Return the count-intercept formula for a zero-inflated formula fit. The
outcome and response-label names follow the selected `modelframe` view,
including both count terms for grouped binomial.
"""
function terms(fit::ZiFit; format=:native)
    grid = _zi_report_grid(fit, :terms)
    outcome, response = _retained_training_columns(grid.outcome_key, grid.response_column, grid.is_wide, format)
    return _retained_outcome_terms(outcome, response)
end

function _zi_training_counts(fit::ZiFit, y)
    if y === nothing
        fit.training === nothing && throw(ArgumentError("Supply the original response matrix as y."))
        y = fit.training.values
    end
    y isa AbstractMatrix{<:Real} && size(y, 1) == length(fit.β) ||
        throw(ArgumentError("y must be a real matrix with one row per fitted response."))
    _zi_check_trials(fit, y)
    all(v -> isfinite(v) && isinteger(v) && v >= 0, y) ||
        throw(ArgumentError("y must contain finite nonnegative whole counts."))
    if fit.family === :zi_binomial
        all(y .<= fit.trials) || throw(ArgumentError("Success counts cannot exceed the fitted trials."))
    end
    return y
end

function _zi_fitted_cells(fit::ZiFit, y, row_order)
    indices = if row_order === nothing
        eachindex(vec(y))
    else
        row_order isa AbstractVector{<:Integer} && !(eltype(row_order) <: Bool) &&
            length(row_order) == length(y) && isperm(row_order) ||
            throw(ArgumentError("row_order must be a permutation of the training-grid indices."))
        row_order
    end
    fit.family === :zi_binomial || return indices
    return [i for i in indices if fit.trials[i] > 0]
end

function _zi_seed(seed)
    (seed === nothing || seed isa Integer && !(seed isa Bool)) ||
        throw(ArgumentError("seed must be a signed integer in R's seed range."))
    return _coefficient_seed(seed)
end

function _zi_simulation_draw(fit, eta, response, unit, rng, stream)
    pi = fit.zi[response]
    if stream === nothing
        return rand(rng) < pi ? 0 : rand(rng, _zi_count_distribution(fit, eta, response, unit))
    end
    _r_binomial!(stream, 1, pi) == 1 && return 0
    if fit.family === :zi_binomial
        return _r_binomial!(stream, fit.trials[response, unit], inv(1 + exp(-eta)))
    elseif fit.family === :zi_nbinom2
        return _r_negative_binomial!(stream, exp(eta), fit.phi[response])
    end
    return _r_poisson!(stream, exp(eta))
end

function _zi_simulation_draws(fit::ZiFit, y, cells, nsim, rseed, condition_on_RE, unit_order)
    p, n = size(y)
    units = if unit_order === nothing
        1:n
    else
        unit_order isa AbstractVector{<:Integer} && !(eltype(unit_order) <: Bool) &&
            length(unit_order) == n && isperm(unit_order) ||
            throw(ArgumentError("unit_order must be a permutation of the training columns."))
        unit_order
    end
    rng = default_rng()
    stream = isnothing(rseed) ? nothing : _RUniformStream(rseed)
    eta = condition_on_RE ? predict(fit, y; type=:link) : Matrix{Float64}(undef, p, n)
    draws = Matrix{Int}(undef, length(cells), nsim)
    coords = CartesianIndices(y)
    for j in axes(draws, 2)
        if !condition_on_RE
            K = size(fit.Λ, 2)
            scores = [isnothing(stream) ? randn(rng) : _r_normal!(stream) for _ in 1:K, _ in units]
            view(eta, :, units) .= fit.β .+ fit.Λ * scores
        end
        for (i, cell) in enumerate(cells)
            response, unit = Tuple(coords[cell])
            draws[i, j] = _zi_simulation_draw(fit, eta[cell], response, unit, rng, stream)
        end
    end
    return draws
end

"""
    simulate(fit::ZiFit; rule = :gllvmtmb, y = nothing, nsim = 1, seed = nothing,
             condition_on_RE = false, row_order = nothing, unit_order = nothing,
             newdata = nothing)

Draw one column per replicate and one row per fitted measurement for a
zero-inflated Poisson, NB2, or grouped binomial fit. A signed integer
`seed` uses the pinned R stream. By default each draw starts with new
unit scores. Set `condition_on_RE = true` to hold the fitted scores fixed.

Wide and long formula fits retain the training grid. For a matrix fit supply it
as `y`. Use `row_order` to restore the original long row order, and
`unit_order` to draw scores in the R fitted factor-level order when
it differs from the columns of `y`. Both are permutations of the
complete grid or its unit columns, respectively. Zero-trial
grouped-binomial cells consume no observation draws. Every retained
unit column gets a score in a marginal replicate, even when that unit
has no measured cells.

For the native response-by-unit matrix of fresh draws use
`simulate(fit, n)`.

Passing `newdata` other than `nothing` throws an `ArgumentError`.
Only the fitted training rows are simulated.
"""
function simulate(fit::ZiFit; rule=:gllvmtmb, y=nothing, nsim=1, seed=nothing,
                  condition_on_RE::Bool=false, row_order=nothing, unit_order=nothing,
                  newdata=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the fitted-row simulation."))
    isnothing(newdata) || throw(ArgumentError("This simulation requires training rows."))
    nsim isa Integer && !(nsim isa Bool) && 1 <= nsim <= typemax(Int32) ||
        throw(ArgumentError("nsim must be a positive signed 32-bit integer."))
    rseed = _zi_seed(seed)
    y = _zi_training_counts(fit, y)
    cells = _zi_fitted_cells(fit, y, row_order)
    return _zi_simulation_draws(fit, y, cells, Int(nsim), rseed, condition_on_RE, unit_order)
end
