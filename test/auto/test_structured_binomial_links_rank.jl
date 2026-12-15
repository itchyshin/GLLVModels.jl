using GLLVModels, LinearAlgebra, Test

@testset "Structured noncanonical binomial log probabilities and derivative signs" begin
    G = GLLVModels
    y = [0, 3, 1, 5, 2, 4, 7, 2, 9, 0]
    trials = collect(2:11)
    # Independent multiprecision log-probabilities and their derivatives.
    points = (
        (ProbitLink(), 0.25, (-30.53121276562602, -9.521028097769955, 41.09428392965966, -2.056983607355069)),
        (ProbitLink(), -10.0, (-1741.01717177007, 333.2370767207629, 32.68830253175334, -0.05895121293984473)),
        (ProbitLink(), 10.0, (-1687.7858866195576, -323.1389834868004, 31.697747909579, 0.05716481254772822)),
        (ProbitLink(), -32.0, (-17025.111166452096, 1057.0292456041934, 32.967960743695598, -0.001990841015366831)),
        (ProbitLink(), -150.0, (-371430.06216460783, 4950.219980448789, 32.99853372429965, -1.954513171660980e-5)),
        (CLogLogLink(), 0.25, (-36.17335900974698, -24.861139929587245, 53.677805765496165, 45.96874900166107)),
        (CLogLogLink(), -32.0, (-1040.3847618031591, 32.999999999999386, 6.142120291310666e-13, 6.142120291310658e-13)),
        (CLogLogLink(), 32.0, (-2.5268147258457666e15, -2.5268147258457822e15, 2.5268147258457822e15, 2.5268147258457822e15)),
        (CLogLogLink(), -6.0, (-182.50497283543526, 32.879797416013923, 0.1201856874072962, 0.1201518942601161)),
    )
    for (link, eta, expected) in points
        terms = G._binomial_rank_cell.(y, trials, eta, Ref(link))
        for (field, value) in zip((:logmass, :score, :weight, :weight_eta), expected)
            @test sum(t -> getproperty(t, field), terms) ≈ value rtol=1e-8 atol=0
        end
        point = G._binomial_rank_loading_value(y, trials, zeros(length(y), 1), fill(eta, length(y)), link)
        @test point.value ≈ first(expected) rtol=2e-14
        @test point.mode_gradient == point.logdet_curvature == 0.0
    end
    @test G._binomial_rank_cell(1, 1, -800.0, CLogLogLink()) ==
        (; logmass=-800.0, score=1.0, weight=0.0, weight_eta=0.0)
    @test G._binomial_rank_cell(1, 1, 1e4, CLogLogLink()) ==
        (; logmass=0.0, score=0.0, weight=0.0, weight_eta=0.0)
    @test G._binomial_rank_cell(0, 1, -1e200, ProbitLink()) ==
        (; logmass=0.0, score=0.0, weight=0.0, weight_eta=0.0)
    rare = G._binomial_rank_cell(1, 1, -500.0, CLogLogLink())
    @test rare.weight ≈ exp(-500) / 2 rtol=1e-14 atol=0
    @test rare.weight_eta ≈ rare.weight rtol=1e-14 atol=0
    certain = G._binomial_rank_cell(1, 1, log(725.0), CLogLogLink())
    @test certain.score > 0 && certain.weight > 0 && certain.weight_eta < 0
    @test G._binomial_rank_loading_value([1], [2], zeros(1, 1), [701.0], CLogLogLink()) === nothing
end

@testset "Structured noncanonical binomial rank selection" begin
    G = GLLVModels
    Y = [0 1 2 0 2 3 3 3 2 1 0 0;
         3 2 0 2 2 1 0 1 0 1 3 2;
         2 3 2 2 1 0 1 0 3 3 1 0]
    trials = [3 4 3 4 3 4 3 4 3 4 3 4;
              4 3 4 3 4 3 4 3 4 3 4 3;
              3 4 4 3 4 3 4 3 4 3 4 3]
    binary = Int.(Y .>= 2)
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep, common=true)]
    kernels = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = G._rank_source_span(sources, kernels, p)
    factors = G._rank_kernel_factors(sources, lift, p)
    design = G._trait_mean_design(p, n)
    family = G.Binomial()
    ranks = (phy=[1], tip=[0])
    for link in (ProbitLink(), CLogLogLink())
        for (data, N) in ((Y, trials), (binary, nothing))
            denominators = N === nothing ? ones(Int, p, n) : N
            selected = select_lv(data, sources; family, link, N, ranks, criterion=:bic, site_groups=groups, iterations=0)
            candidate = only(selected.attempts)
            @test candidate.status === :nonconverged
            @test candidate.nobs == length(data) && candidate.npar == 10
            @test candidate.bic ≈ -2candidate.loglik + log(length(data)) * candidate.npar
            @test candidate.aic ≈ -2candidate.loglik + 2candidate.npar
            fit = candidate.fit
            @test fit.link isa typeof(link)
            @test fit.successes == data && fit.trials == denominators
            @test fit.optimizer_attempts == 1
            @test only(fit.optimizer_diagnostics).mode_gradient <= 1e-10
            @test only(fit.optimizer_diagnostics).logdet_curvature >= 0
            theta = fit.parameters
            @test length(theta) == candidate.npar
            fg(t, gradient=nothing) = G._laplace_rank_fg!(
                true, gradient, t, vec(data), vec(denominators), design, projected, sources, p;
                family, lift, binomial_link=link, kernel_factors=factors)
            @test -fg(theta) ≈ candidate.loglik
            point = theta + 0.2sin.(eachindex(theta))
            grad = similar(theta)
            @test isfinite(fg(point, grad))
            for j in eachindex(point)
                step = zeros(length(point))
                step[j] = 2e-5
                @test grad[j] ≈ (fg(point + step) - fg(point - step)) / 4e-5 atol=1e-6 rtol=1e-6
            end
        end
        @test_throws r"predictive scoring.*unsupported" select_lv(Y, sources; family, link, ranks, criterion=:blocked_cv)
        @test_throws r"predictive scoring.*unsupported" fit_gllvm(Y, sources; family, link, ranks, criterion=:blocked_cv)
        @test_throws r"complete responses" select_lv(Y, sources; family, link, ranks, criterion=:aic,
                                                      mask=Y .> 0, N=trials)
        @test_throws r"all single trials or all grouped trials" select_lv(binary, sources; family, link, ranks,
            criterion=:aic, N=ifelse.(trials .== 3, 1, trials))
        @test_throws r"integer trials" select_lv(Y, sources; family, link, ranks, criterion=:aic, N=trials .+ 0.5)
    end
    @test_throws r"supports LogitLink, ProbitLink or CLogLogLink" select_lv(Y, sources; family, link=LogLink(),
                                                                          ranks, criterion=:aic, N=trials)
    logit_sources = [SourceCovariance([0.6^abs(i-j) for i in 1:n, j in 1:n]; groups=1:n, name=:phy, rank=1, unique=true),
                     SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, mode=:indep, common=true)]
    default = select_lv(Y, logit_sources; family, ranks, criterion=:aic, N=trials, iterations=0)
    logit = select_lv(Y, logit_sources; family, ranks, criterion=:aic, N=trials, link=LogitLink(), iterations=0)
    @test only(default.attempts).status === only(logit.attempts).status === :nonconverged
    @test only(default.attempts).loglik == only(logit.attempts).loglik
end
