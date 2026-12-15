using ForwardDiff, GLLVModels, LinearAlgebra, Test

@testset "Structured ZINB2 observed cell derivatives" begin
    G = GLLVModels
    function density(y, eta, logit, logsize)
        pi = inv(1 + exp(-logit))
        r, mu = exp(logsize), exp(eta)
        d = r * log(r / (r + mu)) + y * log(mu / (r + mu)) +
            G.loggamma(r + y) - G.loggamma(r) - G.loggamma(Float64(y) + 1)
        return iszero(y) ? log(pi + (1-pi) * exp(d)) : log1p(-pi) + d
    end
    d1 = ForwardDiff.derivative
    negative = 0
    for y in (0, 4), eta in (-1.1, 0.8, 2.1), logit in (-1.3, 0.25), size in (0.9, 4.3)
        s = log(size)
        u(e, l, t) = d1(x -> density(y, x, l, t), e)
        w(e, l, t) = -d1(x -> u(x, l, t), e)
        point = G._zinb2_rank_cell(y, eta, logit, size)
        @test point.logmass ≈ density(y, eta, logit, s) atol=1e-12
        @test point.score ≈ u(eta, logit, s) atol=1e-12
        @test point.weight ≈ w(eta, logit, s) atol=1e-12
        @test point.weight_eta ≈ d1(x -> w(x, logit, s), eta) atol=1e-11
        @test point.density_logit ≈ d1(x -> density(y, eta, x, s), logit) atol=1e-12
        @test point.score_logit ≈ d1(x -> u(eta, x, s), logit) atol=1e-12
        @test point.weight_logit ≈ d1(x -> w(eta, x, s), logit) atol=1e-11
        @test point.density_size ≈ d1(x -> density(y, eta, logit, x), s) atol=1e-12
        @test point.score_size ≈ d1(x -> u(eta, logit, x), s) atol=1e-12
        @test point.weight_size ≈ d1(x -> w(eta, logit, x), s) atol=1e-11
        negative += point.weight < 0
    end
    @test negative > 0
    @test isfinite(G._zinb2_rank_cell(4, -800.0, 0.0, 1.9).logmass)
    @test isfinite(G._zinb2_rank_cell(4, 800.0, 0.0, 1.9).logmass)
    @test G._zinb2_rank_cell(0, 800.0, 0.0, 1.9).logmass ≈ -log(2)
end

@testset "Structured ZINB2 frozen joint likelihood and gradient" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4 2 0 2 1 2 4;
         1 0 5 2 5 3 0 0 6 4 1 0 0 4 3 2 0 2;
         1 0 0 2 4 1 0 3 1 0 1 0 2 5 0 0 3 0]
    p, n = size(Y)
    groups = repeat(1:6; inner=3)
    K = [0.48^abs(i-j) for i in 1:6, j in 1:6] + 1e-8I
    sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, rank=1, unique=true)]
    design = G._trait_mean_design(p, n)
    raw = [s.projection * s.covariance * s.projection' for s in sources]
    y = vec(Float64.(Y))
    logfactorials = G.loggamma.(y .+ 1)
    family = zi_nbinom2()
    beta = log.([1.8, 3.2, 2.2])
    pi = [0.23, 0.35, 0.48]
    logit = log.(pi ./ (1 .- pi))
    sizes = [0.9, 2.6, 6.1]
    points = (
        ((phy=0, tip=0), -96.9455097354927, 1.061466133016729,
         [0.16883494828897402,-1.1920625995440921,-1.2625607000435912,
          -1.4648836469013038,-1.4887349556669283,-1.8779142305220677,
          2.7178919367662675,1.19887268430605,0.25975929407411069]),
        ((phy=1, tip=0), -97.9112372975143, 1.08667165232568,
         [0.20247594871400887,-1.2201823375396577,-1.2907602016727366,
          -1.4746179101871502,-1.4982925822153468,-1.885655458521863,
          2.5673769239692428,1.1226992712203461,0.24252831600078598]),
        ((phy=0, tip=1), -98.228703249573, 1.076318545375725,
         [0.17301293373422516,-1.1055756948807165,-1.3943586782395683,
          -1.4577445710828436,-1.4680721423631169,-1.9142409732070784,
          2.6196266135565072,1.0361075068765015,0.23078958435467606]),
        ((phy=1, tip=1), -99.120740417661, 1.1257203441218735,
         [0.23730554229614395,-1.1575084072072701,-1.3705598426216676,
          -1.4698312958078874,-1.4735465820853235,-1.9231487591719487,
          2.446533194602484,0.98585991381921878,0.2174130395593368]),
    )
    for (ranks, expected, eig, native_gradient) in points
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        kernel_factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), logit, log.(sizes))
        @test length(theta) == 15 + 3sum(values(ranks))
        point = G._zip_rank_point(theta, y, design, candidates, p, logfactorials; lift, kernel_factors, family)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ eig atol=1e-7 rtol=0
        @test count(<(0), point.weight) == 14
        @test point.mode_gradient <= 1e-10
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, y, design, projected, candidates, p;
                                            lift, kernel_factors, logfactorials, family)
        gradient = similar(theta)
        @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
        @test -[gradient[1:p]; gradient[end-2p+1:end]] ≈ native_gradient atol=1e-7 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg(theta + step) - fg(theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
end

@testset "Structured ZINB2 numerical and public admission guards" begin
    G = GLLVModels
    loading = 0.45 .* Matrix{Float64}(I, 2, 2)
    regular = G._zip_rank_loading_value([0, 4], loading, fill(log(2.8), 2), fill(-log(3), 2);
                                       sizes=fill(4.3, 2))
    @test regular.message === nothing
    @test regular.value ≈ -3.56601451914031 atol=1e-8
    @test regular.minimum ≈ 0.9521905429914356 atol=1e-7
    @test all(r -> occursin("strictly between", G._zip_rank_loading_value(
        [0, 4], loading, fill(log(2.8), 2), fill(-log(3), 2); sizes=[r, 4.3]).message),
        (1e-6, 1e4, Inf, NaN))
    singular = G._zip_rank_loading_value([0, 4], sqrt(2.4431543435502596) .* Matrix{Float64}(I, 2, 2),
        fill(2.1511887760281585, 2), fill(-log(3), 2); sizes=fill(4.3, 2))
    @test singular.value == -Inf && occursin("evaluation floor", singular.message)
    @test singular.minimum ≈ 0.05 atol=1e-8
    positive = G._zip_rank_loading_value([0], reshape([sqrt(5.1278598318698547)], 1, 1),
                                         [1.960418316670234], [0.0]; sizes=[4.3])
    @test positive.minimum ≈ 0.12 atol=1e-8
    @test positive.value == -Inf && occursin("log mass is positive", positive.message)
    @test positive.raw_value ≈ 0.392571468026535 atol=1e-8
    point = (; beta=[0.2], zi=[0.4], sizes=[4.3], mode_gradient=1e-12, minimum=0.105, loglik=-5.0)
    @test occursin("0.11 fit threshold", G._zinb2_rank_diagnostic(point, nothing))
    @test occursin("strictly between", G._zinb2_rank_diagnostic(merge(point, (; sizes=[1e4])), nothing))

    Y = [0 1 3 0 2 0 4 2 1 0 0 4; 1 0 5 2 5 3 0 0 6 4 1 0; 1 0 0 2 4 1 0 3 1 0 1 0]
    groups = repeat(1:4; inner=3)
    sources = [SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep)]
    ranks = (phy=[0], tip=[0])
    opts = (; family=zi_nbinom2(), ranks, criterion=:bic, iterations=0)
    result = select_lv(Y, sources; opts..., site_groups=groups)
    row = only(result.attempts)
    @test row.status === :nonconverged && result.best === nothing
    @test row.nobs == length(Y) && row.npar == 15
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(4) * row.npar
    @test row.fit isa G.ZINB2RankSourcesFit
    @test row.fit.sizes == exp.(row.fit.parameters[end-2:end])
    @test all(r -> 1e-6 < r < 1e4, row.fit.sizes)
    @test all(z -> 0 < z < 1, row.fit.zi)
    @test row.fit.mode_gradient <= 1e-10 && row.fit.minimum >= 0.1
    @test_throws r"zero-inflated NB2 blocked CV is unavailable" select_lv(Y, sources;
        family=opts.family, ranks, criterion=:blocked_cv, site_groups=groups, folds=repeat(1:2; inner=6))
    @test_throws r"zero-inflated NB2 blocked CV is unavailable" fit_gllvm(Y, sources;
        family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"complete responses" select_lv(Y, sources; opts..., mask=Y .> 0)
    @test_throws r"zero and positive counts" select_lv(Y .+ 1, sources; opts...)
    @test_throws r"zero and positive counts" select_lv(zeros(Int, size(Y)), sources; opts...)
    @test_throws r"no trial counts" select_lv(Y, sources; opts..., N=ones(Int, size(Y)))
end
