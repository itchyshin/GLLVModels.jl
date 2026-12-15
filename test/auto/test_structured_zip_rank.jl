using ForwardDiff, GLLVModels, LinearAlgebra, Test

@testset "Structured zero-inflated Poisson observed cell derivatives" begin
    G = GLLVModels
    function density(y, eta, logit)
        pi = inv(1 + exp(-logit))
        m = exp(eta)
        y == 0 && return log(pi + (1 - pi) * exp(-m))
        return log1p(-pi) + y*eta - m - sum(log, 1:y)
    end
    derivative = ForwardDiff.derivative
    negative = 0
    for y in (0, 1, 5), eta in (-2.1, 0.0, 1.2, 2.1), logit in (-1.3, 0.25)
        dmean(e, l) = derivative(x -> density(y, x, l), e)
        w(e, l) = -derivative(x -> dmean(x, l), e)
        point = G._zip_rank_cell(y, eta, logit)
        @test point.logmass ≈ density(y, eta, logit) atol=1e-12
        @test point.score ≈ dmean(eta, logit) atol=1e-12
        @test point.weight ≈ w(eta, logit) atol=1e-12
        @test point.weight_eta ≈ derivative(x -> w(x, logit), eta) atol=1e-11
        @test point.density_logit ≈ derivative(x -> density(y, eta, x), logit) atol=1e-12
        @test point.score_logit ≈ derivative(x -> dmean(eta, x), logit) atol=1e-12
        @test point.weight_logit ≈ derivative(x -> w(eta, x), logit) atol=1e-12
        negative += point.weight < 0
    end
    @test negative > 0
    @test G._zip_rank_cell(1, -800.0, 0.0).logmass ≈ -800 - log(2)
    saturated = G._zip_rank_cell(0, 800.0, 0.0)
    @test saturated.logmass ≈ -log(2)
    @test saturated.score == saturated.weight == saturated.weight_eta == 0.0
    @test G._zip_rank_cell(0, -800.0, 0.0).weight_eta == 0.0
    @test G._zip_rank_cell(2^53, log(2.0^53), 0.0).logmass ≈ -0.5 * log(2pi * 2.0^53) - log(2) atol=1e-12
end

@testset "Structured zero-inflated Poisson frozen joint likelihood and outer gradients" begin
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
    beta = log.([1.8, 3.2, 2.2])
    pi = [0.23, 0.35, 0.48]
    logit = log.(pi ./ (1 .- pi))
    points = (((phy=0, tip=0), -93.0158715316354, 1.1329734529021651),
              ((phy=1, tip=0), -94.3688224120963, 1.1425454039732688),
              ((phy=0, tip=1), -94.6786896859520, 1.1370161890206587),
              ((phy=1, tip=1), -95.9342808089690, 1.2025744310241056))
    for (ranks, expected, eig) in points
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        kernel_factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), logit)
        @test length(theta) == 12 + 3sum(values(ranks))
        point = G._zip_rank_point(theta, y, design, candidates, p, logfactorials; lift, kernel_factors)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ eig atol=1e-7 rtol=0
        @test point.mode_gradient <= 1e-10
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, y, design, projected, candidates, p;
                                              lift, kernel_factors, logfactorials)
        gradient = similar(theta)
        @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg(theta + step) - fg(theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
end

@testset "Structured zero-inflated Poisson discrete mass and precision guards" begin
    G = GLLVModels
    regular = G._zip_rank_loading_value([0, 4], Matrix{Float64}(I, 2, 2) .* 0.45,
                                       fill(log(2.8), 2), fill(-log(3), 2))
    @test regular.message === nothing
    @test regular.value ≈ -3.45186714563837 atol=1e-8
    @test regular.minimum ≈ 0.896476867072132 atol=1e-7
    near_arguments = ([0, 4], Matrix{Float64}(I, 2, 2) .* sqrt(1.4657650543785237),
                      fill(1.6760678227196908, 2), fill(-log(3), 2))
    near = G._zip_rank_loading_value(near_arguments...)
    @test near.value == -Inf && occursin("evaluation floor", near.message)
    @test near.minimum ≈ 0.05 atol=1e-8
    @test G._zip_rank_loading_value(near_arguments...; eigmin_floor=-Inf).value ≈ -2.78870477742247 atol=1e-8
    loading = reshape([sqrt(3.3258555333285)], 1, 1)
    arguments = ([0], loading, [1.5692632923285], [0.0])
    positive = G._zip_rank_loading_value(arguments...)
    @test positive.minimum ≈ 0.12 atol=1e-8
    @test positive.value == -Inf && occursin("log mass is positive", positive.message)
    @test positive.raw_value ≈ 0.382278452666069 atol=1e-8
    @test G._zip_rank_loading_value(arguments...; reject_positive=false).value ≈ positive.raw_value
    failed = G._zip_rank_loading_value(arguments...; mode_iterations=0)
    @test failed.value == -Inf && occursin("stationarity", failed.message)
    @test occursin("interior", G._zip_rank_loading_value([0], loading, [0.0], [50.0]).message)
    point = (; zi=[0.4], mode_gradient=1e-12, minimum=0.105, loglik=-5.0)
    @test occursin("0.11 fit threshold", G._zip_rank_diagnostic(point, nothing))
    @test G._zip_rank_diagnostic(merge(point, (; minimum=0.11)), nothing) === nothing
end

@testset "Structured zero-inflated Poisson public selector admission" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4; 1 0 5 2 5 3 0 0 6 4 1 0; 1 0 0 2 4 1 0 3 1 0 1 0]
    groups = repeat(1:4; inner=3)
    sources = [SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep)]
    ranks = (phy=[0], tip=[0])
    opts = (; family=zi_poisson(), ranks, criterion=:bic, iterations=0)
    result = select_lv(Y, sources; opts..., site_groups=groups)
    row = only(result.attempts)
    @test row.status === :nonconverged && result.best === nothing
    @test row.nobs == length(Y) && row.npar == 12
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(4) * row.npar
    @test length(row.fit.zi) == size(Y, 1) && all(z -> 0 < z < 1, row.fit.zi)
    @test row.fit.mode_gradient <= 1e-10
    @test row.fit.minimum >= 0.1
    @test row.fit.optimizer_attempts == 1
    @test !only(row.fit.optimizer_diagnostics).accepted
    @test_throws r"blocked CV is unavailable" select_lv(Y, sources; family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"blocked CV is unavailable" fit_gllvm(Y, sources; family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"complete responses" select_lv(Y, sources; opts..., mask=Y .> 0)
    @test_throws r"zero and positive counts" select_lv(Y .+ 1, sources; opts...)
    @test_throws r"zero and positive counts" select_lv(zeros(Int, size(Y)), sources; opts...)
    @test_throws ArgumentError select_lv(Y .+ 0.15, sources; opts...)
    @test_throws r"no trial counts" select_lv(Y, sources; opts..., N=ones(Int, size(Y)))
    @test_throws r"intercepts per trait" select_lv(Y, sources; opts..., X=ones(length(Y), 1))
end
