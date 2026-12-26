using Test
using GLLVModels
using StatsModels
using Random

# Raw InexactError from the temporal routes:
# - an AR1 series with two occasions 2^63 or more apart passed the "integer-valued"
#   check and stopped at `Int(gap)` in fit_temporal_gllvm, or at the lag in the
#   likelihood; forecast_temporal stopped at the same lag;
# - profile_temporal(ystep = 0) and (ystep = NaN) stopped at
#   `ceil(Int, 5 ytol / ystep)`.
# profile_temporal with a negative ystep or ytol, or h = 0, took no step and
# returned `missing` bounds, the value it reports for a failed profile.
@testset "temporal routes: no raw InexactError, no silent empty profile" begin
    function panel(; scale = 1.0, rng = Random.Xoshiro(20261214))
        series = String[]; occ = Float64[]; trait = String[]; value = Float64[]
        for s in 1:4, t in 1:6, j in 1:3
            push!(series, "s$s"); push!(occ, scale * t); push!(trait, "t$j")
            push!(value, randn(rng))
        end
        return (series = series, occ = occ, trait = trait, value = value)
    end
    f = @formula(value ~ 0 + trait)
    ar1 = temporal_indep(:(0 + trait | series), :occ)
    caught(g) = try
        g()
        nothing
    catch e
        e
    end

    # A gap that does not fit in Int64: the temporal contract error. With scale = 2.0^61
    # each gap fits and only the lag from the first to the last occasion does not.
    for scale in (1e19, 1e300, -1e19, 2.0^61)
        err = caught(() -> fit_temporal_gllvm(panel(scale = scale); formula = f, temporal = ar1))
        @test err isa TemporalContractError
        @test err !== nothing && occursin("gap that is too large", sprint(showerror, err))
    end
    # OU takes elapsed time and has no integer limit.
    ou = fit_temporal_gllvm(panel(scale = 1e19); formula = f,
        temporal = temporal_indep(:(0 + trait | series), :occ; structure = :ou), iterations = 0)
    @test isfinite(ou.loglik)

    # Large exact integer occasions still fit, and give the fit of the shifted panel.
    base = panel()
    fit = fit_temporal_gllvm(base; formula = f, temporal = ar1)
    shifted = merge(base, (occ = base.occ .+ 2.0^52,))
    fit_shift = fit_temporal_gllvm(shifted; formula = f, temporal = ar1)
    @test fit_shift.loglik == fit.loglik
    @test fit_shift.time_value == fit.time_value

    # The limit is on the gap, not on the occasion: integer Unix nanosecond stamps (Int64,
    # beyond 2^53) fit, as do 2^53 + 2k and occasions beyond the Int64 range. Each panel
    # has the lags of `panel(scale = step)`, so it must give exactly that fit.
    for (origin, step) in ((1_765_670_400_000_000_000, 1024), (2^53, 2), (2.0^64, 4096))
        big = merge(base, (occ = [origin + step * round(Int, t) for t in base.occ],))
        fit_big = fit_temporal_gllvm(big; formula = f, temporal = ar1)
        fit_ref = fit_temporal_gllvm(panel(scale = step); formula = f, temporal = ar1)
        @test fit_big.loglik == fit_ref.loglik
        @test fit_big.time_value == fit_ref.time_value
        @test fit_big.converged == fit_ref.converged
        fc(ft, t) = forecast_temporal(ft, (series = fill("s1", 3), occ = fill(t, 3),
            trait = ["t1", "t2", "t3"])).est
        @test fc(fit_big, origin + 7 * step) == fc(fit_ref, 7 * step)
    end

    # forecast_temporal: the same limit on the lag.
    nd(t) = (series = fill("s1", 3), occ = fill(t, 3), trait = ["t1", "t2", "t3"])
    err = caught(() -> forecast_temporal(fit, nd(1e19)))
    @test err isa TemporalContractError
    @test err !== nothing && occursin("forecast lag is too large", sprint(showerror, err))
    @test length(forecast_temporal(fit, nd(7.0)).est) == 3

    # profile_temporal: step arguments are checked.
    for kw in ((ystep = 0,), (ystep = NaN,), (ystep = -1,), (ystep = Inf,), (ytol = 0,),
               (ytol = -2,), (ytol = NaN,), (h = 0,), (h = NaN,), (h = Inf,))
        @test caught(() -> profile_temporal(fit; kw...)) isa ArgumentError
    end
    pr = profile_temporal(fit)
    @test pr.lower !== missing && pr.upper !== missing && pr.lower < pr.estimate < pr.upper
    pr2 = profile_temporal(fit; ystep = 0.5, ytol = 3.0, h = -1e-4)     # a negative h walks down first
    @test pr2.lower !== missing && pr2.upper !== missing
    @test isapprox(pr2.lower, pr.lower; atol = 1e-3) && isapprox(pr2.upper, pr.upper; atol = 1e-3)
end
