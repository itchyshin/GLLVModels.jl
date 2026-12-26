module W28ZipRankParityTests

using Test
import Random
import GLLVModels as G

@testset "Structured zero-inflated rank fit interface" begin
    rng = Random.Xoshiro(28019)
    beta = randn(rng, 2)
    logits = [0.0, log(3.0)]
    theta = [beta; zeros(2); logits]
    fields = (beta, logits, [0.5, 0.75], [ones(2, 2)])
    stats = (-7.5, 6, true, 1e-9, 1e-12, 0.11, 1, NamedTuple[])
    zip = G.ZIPRankSourcesFit(fields..., theta, stats...)
    nb = G.ZINB2RankSourcesFit(fields..., [theta; log(2.0); log(4.0)], stats..., [2.0, 4.0])
    zib = G.ZIBRankSourcesFit(fields..., theta, stats..., :zi_binomial, fill(4, 2, 3), [-7.5])
    for (fit, k) in ((zip, 6), (nb, 8), (zib, 6))
        @test G.StatsAPI.coef(fit) == beta
        @test G.StatsAPI.nobs(fit) == 6
        @test G.StatsAPI.dof(fit) == k
        @test G.StatsAPI.loglikelihood(fit) == -7.5
        @test G.isconverged(fit)
        expected = "$(nameof(typeof(fit)))(traits=2, sources=1, nobs=6, dof=$k, logLik=-7.5, converged=true)"
        @test repr(fit) == expected
        @test sprint(show, MIME"text/plain"(), fit) == expected
    end
    failed = G.ZIPRankSourcesFit(fields..., theta, -7.5, 6, false, 0.1, 0.0, 0.11, 1, NamedTuple[])
    @test !G.isconverged(failed)
    @test occursin("converged=false", repr(failed))

    @test G._zip_rank_diagnostic(zip, nothing) === nothing
    @test G._zib_rank_diagnostic(zib, nothing) === nothing
    @test G._zinb2_rank_diagnostic(nb, nothing) === nothing
    nb.sizes[2] = 3.0
    @test occursin("log sizes", G._zinb2_rank_diagnostic(nb, nothing))
end

@testset "R zero-inflation diagnostic contract" begin
    base = (; beta=[1.0], zi=[0.5], logit_zi=[0.0], mode_gradient=1e-10, minimum=0.11, loglik=0.0)
    check(; kwargs...) = G._zip_rank_diagnostic(merge(base, (; kwargs...)), nothing)
    @test check() === nothing
    for ll in (-Inf, Inf, NaN)
        @test occursin("finite", check(loglik=ll))
    end
    @test occursin("positive", check(loglik=eps()))
    @test occursin("per trait", check(zi=Float64[]))
    @test occursin("per trait", check(zi=[0.5, 0.5]))
    for z in (0.0, 1.0, NaN)
        @test occursin("interior", check(zi=[z]))
    end
    for logits in (Float64[], [Inf], [NaN], [1.0])
        @test occursin("logits", check(logit_zi=logits))
    end
    @test check(zi=[exp(-700.0)], logit_zi=[-700.0]) === nothing
    @test occursin("0.11", check(minimum=prevfloat(0.11)))
    @test occursin("stationarity", check(mode_gradient=nextfloat(1e-10)))
    @test G._zip_rank_diagnostic((; zi=[0.5], mode_gradient=0.0, minimum=1.0, loglik=-1.0), nothing) === nothing
    short = merge(base, (; sizes=[2.0], parameters=Float64[]))
    @test occursin("log sizes", G._zinb2_rank_diagnostic(short, nothing))
end

@testset "Complete and measured count contracts" begin
    Y = [0 2 0; 1 0 2]
    mask = Bool[1 1 0; 1 1 1]
    for family in (G.ZiPoisson(), G.ZiNbinom2(), G.ZiBinomial())
        trials = family isa G.ZiBinomial ? 4.0 : nothing
        opts = (; family, trials)
        @test_throws ArgumentError G._zip_rank_validate(vec(Y); opts...)
        @test_throws ArgumentError G._zip_rank_validate(zeros(0, 2); opts...)
        @test_throws ArgumentError G._zip_rank_validate(zeros(2, 0); opts...)
        @test_throws ArgumentError G._zip_rank_validate([0 missing; 1 0]; opts...)
        @test_throws ArgumentError G._zip_rank_validate(Any[0 "two"; 1 0]; opts...)
        @test_throws ArgumentError G._zip_rank_observed(Y, Int.(mask); opts...)
        @test_throws DimensionMismatch G._zip_rank_observed(Y, trues(2, 2); opts...)
        @test_throws ArgumentError G._zip_rank_observed(Y, falses(size(Y)); opts...)
        data = [0 2 missing; 1 0 2]
        observed = G._zip_rank_observed(data, mask; opts...)
        @test observed.y == [0, 1, 2, 0, 2]
        @test observed.traits == [1, 2, 1, 2, 2]
        @test_throws ArgumentError G._zip_rank_observed(data, trues(size(Y)); opts...)
        @test_throws ArgumentError G._zip_rank_observed(Y, Y .> 0; opts...)
    end
    family = G.ZiBinomial()
    for trials in (4, 4.0, fill(4.0, size(Y)))
        @test G._zip_rank_validate(Y; family, trials) == fill(4, size(Y))
        @test G._zip_rank_observed(Y, mask; family, trials).trials == fill(4, 5)
    end
    @test G._zip_rank_validate(Y; family, trials=2.0^53) == fill(2^53, size(Y))
    for trials in (true, 0, -1, 2.5, Inf, NaN, 2^53 + 1, "4")
        @test_throws ArgumentError G._check_zib_rank_trials_shape(Y, trials)
    end
    @test_throws ArgumentError G._zip_rank_validate(Y; family, trials=2.5)
    @test_throws ArgumentError G._zip_rank_observed(Y, mask; family, trials=2.5)
    @test G._zib_rank_mask(Y, 4.0, mask) == mask
    @test_throws DimensionMismatch G._zib_rank_mask(Y, ones(3, 2), mask)
    @test_throws ArgumentError G._zib_rank_mask(Y, 4.0, Int.(mask))
    N = [4.0 4.0 NaN; 4.0 4.0 4.0]
    @test G._zip_rank_observed(Y, mask; family, trials=N).trials == fill(4, 5)
    @test_throws ArgumentError G._zip_rank_validate(Y; family, trials=N)
    @test_throws ArgumentError G._zip_rank_observed(Y, mask; family, trials=1.0)
end

@testset "Optimizer controls before fitting" begin
    @test G._zip_rank_iterations(1e-6, Int32(0), "ZIP") === 0
    for tol in (true, 0.0, -1.0, Inf, NaN, missing, "small")
        @test_throws r"ZIP g_tol" G._zip_rank_iterations(tol, 10, "ZIP")
    end
    for limit in (false, -1, 1.5, missing, big(typemax(Int)) + 1)
        @test_throws r"ZIB iterations" G._zip_rank_iterations(1e-6, limit, "ZIB")
    end
end

end
