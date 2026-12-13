# Refit helpers for fitted Gaussian GLLVM objects (gllvmTMB `update()` twin on
# replayable fits). A direct `fit_gaussian_gllvm` result stores no replay
# bundle. `update` on that object raises `MethodError`, the class recorded by
# the P1 behavioural twin (`test/test_c1_behaviour_p1.jl`): Julia has no
# applicable update for an ordinary engine fit, same as a positional
# `update(temporal_fit, data)`.

"""
    update(fit::GllvmFit; evaluate=true, data=nothing, Y=nothing, kwargs...)

Refit a Gaussian GLLVM fit produced on the public `fit_gllvm(Y; family=Normal())`
trait-intercept route (the scorecard Gaussian base fit). Named keyword overrides
replace the saved fitting arguments; `data` or `Y` supplies a new response matrix.

This mirrors gllvmTMB's `update()` on fits that store a replayable call. Fits
without a replay bundle (direct `fit_gaussian_gllvm` calls, non-Gaussian routes,
or structural variants) raise `MethodError`. Temporal fits use
[`update(::TemporalGaussianFit)`](@ref).

`evaluate=false` is accepted for call-shape compatibility with R and returns the
same refitted object as `evaluate=true` (Julia has no unevaluated call object).
"""
function update(fit::GllvmFit; evaluate::Bool = true,
        data::Union{Nothing,AbstractMatrix} = nothing,
        Y::Union{Nothing,AbstractMatrix} = nothing, kwargs...)
    replay = getfield(fit, :replay)
    # MethodError, not ArgumentError: the P1 twin compares the exception class
    # on `update(::GllvmFit)` for a fit that keeps no call.
    replay === nothing && throw(MethodError(update, (fit,)))
    new_Y = something(Y, data, replay.Y)
    user_kw = NamedTuple(Base.structdiff((; kwargs...),
        NamedTuple{(:evaluate, :data, :Y)}))
    merged = merge(replay.kwargs, user_kw)
    refit = fit_gllvm(new_Y; family = replay.family, K = replay.K, merged...)
    return refit
end

function _gllvm_trait_intercepts_replay(Y::AbstractMatrix, K::Integer, kwargs::NamedTuple)
    common = get(kwargs, :Σ_phy, nothing) !== nothing
    # Keep `missing` entries: fit_gllvm(Normal) derives the observation mask from them, and
    # a replay must hand the same incomplete response back to the refit (#1107).
    Yreplay = Missing <: eltype(Y) ? Matrix{Union{Missing,Float64}}(Y) : Matrix{Float64}(Y)
    return (route = :trait_intercepts, Y = Yreplay, family = Normal(), K = Int(K),
        common_intercept = common, kwargs = kwargs)
end
