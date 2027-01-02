module W28DeltaRankParityTests

using Test, Random
import GLLVModels as G

function options(; kwargs...)
    defaults = (; criterion=:bic, folds=nothing, predictor=nothing, link=nothing,
                mask=nothing, X=nothing, coefficient_names=nothing, N=nothing,
                sigma_eps_fixed=nothing, g_tol=1e-6, iterations=500,
                site_groups=[1, 1, 2, 2], optimizer=nothing)
    G._delta_rank_options(; defaults..., kwargs...)
end

@testset "Structured Delta options before candidate fitting" begin
    @test options() === nothing
    @test options(predictor="shared", link="logit", optimizer="lbfgs") === :lbfgs
    @test options(predictor=:shared, link=:logit, optimizer="bfgs") === :bfgs
    @test options(link=G.LogitLink(), optimizer=:bfgs, iterations=0) === :bfgs
    method = G.Optim.LBFGS()
    @test options(optimizer=method, iterations=Int32(10)) === method
    @test options(criterion=:blocked_cv, folds=[1, 1, 2, 2],
                  site_groups=["a", "a", "b", "b"]) === nothing
    for bad in ("separate", :separate, missing)
        @test_throws ArgumentError options(predictor=bad)
    end
    @test_throws r"logit occurrence" options(link="probit")
    @test_throws r"optimizer must" options(optimizer="unknown")
    @test_throws r"fold assignments" options(folds=[1, 1, 2, 2])
    @test_throws r"Boolean matrix" options(mask=ones(Int, 2, 4))
    @test_throws r"shared intercept" options(X=ones(4, 1))
    @test_throws r"shared intercept" options(coefficient_names=["a"])
    @test_throws r"trial counts" options(N=2)
    @test_throws r"dispersion" options(sigma_eps_fixed=1.0)
    for tol in (0, -1, Inf, NaN, missing, "small")
        @test_throws ArgumentError options(g_tol=tol)
    end
    for n in (-1, 1.5, missing, "500", UInt(typemax(Int)) + UInt(1))
        @test_throws ArgumentError options(iterations=n)
    end
    # Values that ran before this check stay accepted.
    for kw in ((; g_tol = true), (; iterations = true), (; iterations = 500.0),
               (; site_groups = Any[1, 1, " ", " "]),
               (; site_groups = [1.0, 1.0, Inf, Inf]))
        @test options(; kw...) === nothing
    end
    for label in (missing, NaN)
        @test_throws r"site_groups" options(site_groups=Any[1, 1, label, label])
    end
end

@testset "Structured Delta fit and rank eligibility" begin
    rng = Random.Xoshiro(28026)
    groups = [1, 1, 2, 2]
    sources = [G.SourceCovariance([1.0 0.4; 0.4 1.0]; groups, name=:phy, mode=:indep),
               G.SourceCovariance([1.0 0.0; 0.0 1.0]; groups, name=:tip, mode=:indep)]
    ranks = (phy=0:1, tip=0:1)
    Y = [0.0 1 2 3; 2 0 1 4]
    mask = trues(size(Y))
    mask[1, 4] = false
    restart(m, n) = G._check_delta_gamma_restarts(sources, ranks, :blocked_cv, m, Y,
                                                  nothing, n, groups, groups)
    @test restart(mask, 500) === nothing
    @test_throws r"Boolean matrix" restart(Int.(mask), 500)
    @test_throws ArgumentError restart(mask, missing)
    @test_throws ArgumentError restart(mask, 499)

    beta = randn(rng, 2)
    covs = [copy(s.covariance) for s in sources]
    diagnostic(fit) = G._delta_rank_fit_diagnostic(fit, sources, 2, 1e-6)
    for family in (G.DeltaGamma(), G.DeltaLogNormal())
        function fixture(; dispersion=[2.0, 0.5], theta=[beta; zeros(4); log.([2.0, 0.5])],
                         intercepts=beta, ll=-10.25, converged=true, gradient=1e-6,
                         attempts=NamedTuple[(; stage=:native)])
            G.DeltaRankSourcesFit(family, intercepts, covs, dispersion, theta, ll, 7,
                                  converged, gradient, 0.0, attempts)
        end
        fit = fixture()
        @test G.StatsAPI.coef(fit) == beta
        @test G.nobs(fit) == 7
        @test G.dof(fit) == 8
        @test G.loglikelihood(fit) == -10.25
        @test G.isconverged(fit)
        @test !G.isconverged(fixture(converged=false))
        @test sprint(show, fit) == "DeltaRankSourcesFit($(nameof(typeof(family))), traits=2, nobs=7, dof=8, loglik=-10.25, converged=true)"
        @test occursin("converged=false", repr(fixture(converged=false)))
        @test isnothing(diagnostic(fit))
        @test occursin("parameter count", diagnostic(fixture(theta=zeros(7))))
        @test occursin("no optimizer", diagnostic(fixture(attempts=NamedTuple[])))
        @test diagnostic(fixture(attempts=NamedTuple[(; stage=:variance_boundary, message="boundary")])) == "boundary"
        for gradient in (nextfloat(1e-6), Inf, NaN)
            @test occursin("outer gradient", diagnostic(fixture(; gradient)))
        end
        @test occursin("outer gradient", diagnostic(fixture(converged=false)))
        @test occursin("finite", diagnostic(fixture(ll=-Inf)))
        @test occursin("finite", diagnostic(fixture(theta=fill(NaN, 8))))
        @test occursin("intercepts", diagnostic(fixture(intercepts=[0.0])))
        @test occursin("intercepts", diagnostic(fixture(intercepts=[0.0, Inf])))
        for dispersion in (Float64[], [2.0], [0.5, 2.0], [2.0, NaN], [Inf, 0.5], [0.0, 0.5])
            @test occursin("dispersion", diagnostic(fixture(; dispersion)))
        end
        tiny = [1e-10, 0.5]
        @test occursin("numerical boundary", diagnostic(fixture(dispersion=tiny,
            theta=[beta; zeros(4); log.(tiny)])))
    end
end

end
