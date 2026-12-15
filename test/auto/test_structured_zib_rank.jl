using ForwardDiff, GLLVModels, LinearAlgebra, Logging, Test

@testset "Structured ZIB signed cell derivatives" begin
    G = GLLVModels
    d1 = ForwardDiff.derivative
    function mass(y, n, eta, logit)
        p, pi = inv(1 + exp(-eta)), inv(1 + exp(-logit))
        binomial = binomial_coefficient(y, n) * p^y * (1 - p)^(n-y)
        return log((1 - pi) * binomial + (iszero(y) ? pi : 0))
    end
    binomial_coefficient(y, n) = binomial(n, y)
    negative = 0
    for n in (1, 12), y in (0, min(n, 3), n), eta in (-2.1, -0.5, 1.2), logit in (-1.3, 0.25)
        u(e, a) = d1(x -> mass(y, n, x, a), e)
        w(e, a) = -d1(x -> u(x, a), e)
        point = G._zib_rank_cell(y, eta, logit, n)
        @test point.logmass ≈ mass(y, n, eta, logit) atol=1e-12
        @test point.score ≈ u(eta, logit) atol=1e-12
        @test point.weight ≈ w(eta, logit) atol=1e-12
        @test point.weight_eta ≈ d1(x -> w(x, logit), eta) atol=1e-11
        @test point.density_logit ≈ d1(x -> mass(y, n, eta, x), logit) atol=1e-12
        @test point.score_logit ≈ d1(x -> u(eta, x), logit) atol=1e-12
        @test point.weight_logit ≈ d1(x -> w(eta, x), logit) atol=1e-12
        negative += point.weight < 0
    end
    @test negative > 0
    @test G._zib_rank_cell(0, 800.0, 0.0, 12).logmass ≈ -log(2)
    @test G._zib_rank_cell(12, 800.0, 0.0, 12).logmass ≈ -log(2)
    @test G._zib_rank_cell(0, -800.0, 0.0, 12).logmass == 0
    @test G._zib_rank_cell(12, -800.0, 0.0, 12).logmass ≈ -9600 - log(2)
end

@testset "Structured ZIB frozen joint likelihood and adjoint" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4 2 0 2 1 2 4;
         1 0 5 2 5 3 0 0 6 4 1 0 0 4 3 2 0 2;
         1 0 0 2 4 1 0 3 1 0 1 0 2 5 0 0 3 0]
    p, n = size(Y)
    N = [12 + mod(i + j, 4) for i in 1:p, j in 1:n]
    N[1, 1] = 1
    groups = repeat(1:6; inner=3)
    K = [0.48^abs(i-j) for i in 1:6, j in 1:6] + 1e-8I
    sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, rank=1, unique=true)]
    design = G._trait_mean_design(p, n)
    raw = [s.projection * s.covariance * s.projection' for s in sources]
    y = vec(Float64.(Y))
    family = zi_binomial()
    logit(x) = log(x / (1 - x))
    beta = logit.([0.18, 0.27, 0.20])
    alpha = logit.([0.23, 0.35, 0.48])
    fixed = (((phy=0, tip=0), -92.9629305049704, 1.0804140707088088),
             ((phy=1, tip=0), -94.1623420053345, 1.1011180830420382),
             ((phy=0, tip=1), -94.2939826952697, 1.0952687231143035),
             ((phy=1, tip=1), -95.3249695030512, 1.1720496142592387))
    for (ranks, expected, min_precision) in fixed
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), alpha)
        trials = vec(N)
        normalizers = G._zi_rank_normalizers(y, trials)
        point = G._zip_rank_point(theta, y, design, candidates, p, normalizers;
                                  lift, kernel_factors=factors, family, trials)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ min_precision atol=1e-7 rtol=0
        @test length(theta) == G._zip_rank_nparams(family, candidates, p) == 12 + 3sum(values(ranks))
        blocks = G._zib_rank_independent_blocks(candidates, p)
        @test length(blocks) == (ranks == (phy=0, tip=0) ? p : 1)
        @test sum(G._zib_rank_block_logmasses(point, blocks)) ≈ point.value atol=1e-9 rtol=0
        if ranks == (phy=1, tip=0)
            fg(v, gradient=nothing) = G._zip_rank_fg!(true, gradient, v, y, design, projected, candidates, p;
                                                      lift, kernel_factors=factors, family, trials)
            gradient = similar(theta)
            @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
            native = [-1.8535066994910521, -3.9581619056834354, -2.5708504133928334,
                      -0.039085999259497024, -0.55520651397977872, -1.2503294536666532]
            @test -[gradient[1:p]; gradient[end-p+1:end]] ≈ native atol=1e-7 rtol=0
            for j in eachindex(theta)
                step = zeros(length(theta))
                step[j] = 1e-5
                @test gradient[j] ≈ (fg(theta + step) - fg(theta - step)) / 2e-5 atol=1e-6 rtol=1e-6
            end
            changed = copy(N)
            changed[2, 6] += 6
            changed_trials = vec(changed)
            altered = G._zip_rank_point(theta, y, design, candidates, p, G._zi_rank_normalizers(y, changed_trials);
                                        lift, kernel_factors=factors, family, trials=changed_trials)
            @test altered.value ≈ -94.6490677485194 atol=1e-8 rtol=0
        end
    end
end

@testset "Structured ZIB positive independent block mass" begin
    G = GLLVModels
    beta = fill(-0.77471988177546347, 2)
    alpha = zeros(2)
    variance = 3.9335369928719941
    for link in (0.0, 0.2, 1e-30)
        kernel = [1.0 link; link 1.0]
        source = SourceCovariance(kernel; groups=[1, 2], name=:phy, mode=:indep)
        point = G._zip_rank_loading_value([0, 4], Matrix(cholesky(Symmetric(variance .* kernel)).L),
                                          beta, alpha; trials=[12, 15])
        @test point.message === nothing
        blocks = G._zib_rank_independent_blocks([source], 1)
        logmasses = G._zib_rank_block_logmasses(point, blocks)
        @test sum(logmasses) ≈ point.value atol=1e-10 rtol=0
        if iszero(link)
            @test blocks == [[1], [2]]
            @test point.minimum ≈ 0.12 atol=1e-9
            @test point.value ≈ -3.06201255472301 atol=1e-9
            @test first(logmasses) ≈ 0.385924541054208 atol=1e-9
            @test occursin("independent block", G._zib_rank_block_diagnostic(logmasses))
        else
            @test blocks == [[1, 2]]
            @test G._zib_rank_block_diagnostic(logmasses) === nothing
        end
    end
    # Separate the trait blocks when neither source introduces trait covariance.
    independent = SourceCovariance(Matrix{Float64}(I, 2, 2); groups=[1, 1, 2], mode=:indep)
    @test G._zib_rank_independent_blocks([independent], 2) == [[1, 3], [2, 4], [5], [6]]
    # Opposite signs in two sources do not certify independence.
    sources = [SourceCovariance([1.0 r; r 1.0]; groups=[1, 2], mode=:indep) for r in (0.2, -0.2)]
    @test G._zib_rank_independent_blocks(sources, 1) == [[1, 2]]
end

@testset "Structured ZIB admission and selected fit" begin
    G = GLLVModels
    groups = repeat(1:6; inner=6)
    Y = [0 1 2 2 3 2 0 2 3 4 3 3 0 4 5 5 4 5 0 2 2 3 2 3 0 4 5 6 4 5 0 6 7 7 8 7]
    N = reshape([12 + mod(j, 4) for j in eachindex(Y)], size(Y))
    N[1, 1] = 1
    sources = [SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep)]
    options = (; ranks=(tip=[0],), family=zi_binomial(), site_groups=groups)
    @test G._zip_rank_validate(Y; family=options.family, trials=12) == fill(12, size(Y))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic)
    @test_throws DimensionMismatch select_lv(Y, sources; options..., criterion=:aic, N=N')
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=vec(N))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=12.5)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=0)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, sigma_eps_fixed=0.3)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, X=ones(length(Y), 1))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, mask=(Y .> 0))
    @test_throws ArgumentError select_lv(max.(Y, 1), sources; options..., criterion=:aic, N)
    @test_throws ArgumentError select_lv(zero(Y), sources; options..., criterion=:aic, N)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:blocked_cv, N, folds=groups)
    failure = try
        G._zip_rank_validate([0 1 0 1; 0 3 1 2]; family=options.family, trials=[1 1 1 1; 2 5 3 4])
    catch err
        err
    end
    @test failure isa ArgumentError && occursin("single-trial", sprint(showerror, failure))

    selection = select_lv(Y, sources; options..., criterion=:bic_sites, N)
    @test selection.complete
    best = only(selection.attempts)
    @test best.status === :ok
    @test best.nobs == length(Y)
    @test best.npar == 3
    @test best.bic_sites ≈ -2best.loglik + log(6) * 3
    @test sum(best.fit.block_logmasses) ≈ best.loglik atol=1e-9 rtol=0
    fit = with_logger(NullLogger()) do
        fit_gllvm(Y, sources; options..., criterion=:aic, N)
    end
    @test fit isa G.ZIBRankSourcesFit
    @test fit.family === :zi_binomial
    @test fit.trials == N
    @test fit.trials !== N
end
