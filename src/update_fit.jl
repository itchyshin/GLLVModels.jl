# Refit helpers for fitted Gaussian GLLVM objects (gllvmTMB `update()` twin on
# replayable fits). Ordinary engine-only fits without a stored replay bundle
# refuse, matching gllvmTMB's update.gllvmTMB_multi policy for ML fits with no
# saved public call.

const _UPDATE_GLLVMFIT_REFUSAL =
    "update() is supported only for fits that retain a replayable call. " *
    "Refit from the original formula and data."

"""
    update(fit::GllvmFit; evaluate=true, data=nothing, Y=nothing, kwargs...)

Refit a Gaussian GLLVM fit produced on the public `fit_gllvm(Y; family=Normal())`
trait-intercept route (the scorecard Gaussian base fit). Named keyword overrides
replace the saved fitting arguments; `data` or `Y` supplies a new response matrix.

This mirrors gllvmTMB's `update()` on fits that store a replayable call. Fits
without a replay bundle (direct `fit_gaussian_gllvm` calls, non-Gaussian routes,
or structural variants) refuse with an `ArgumentError`. Temporal fits use
[`update(::TemporalGaussianFit)`](@ref).

`evaluate=false` is accepted for call-shape compatibility with R and returns the
same refitted object as `evaluate=true` (Julia has no unevaluated call object).
"""
function update(fit::GllvmFit; evaluate::Bool = true,
        data::Union{Nothing,AbstractMatrix} = nothing,
        Y::Union{Nothing,AbstractMatrix} = nothing, kwargs...)
    replay = getfield(fit, :replay)
    replay === nothing && throw(ArgumentError(_UPDATE_GLLVMFIT_REFUSAL))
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