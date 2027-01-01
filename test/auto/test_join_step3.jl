# Behaviour that exists only since items 12/22/2 and 17/18 were joined with the earlier groups
# (refs #2020, #2046, #1193, #1475, #1568, #1218, #1645).
using GLLVModels, Test, Random, Distributions, TOML

const _J3 = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "zinb_flat_size_1215.toml"))
_j3_Y(name) = reshape(Int.(_J3[name]["Y"]), 5, 80)
_j3_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
_j3_with(fit; kw...) = typeof(fit)((get(kw, k, getfield(fit, k)) for k in fieldnames(typeof(fit)))...)

@testset "Wald: an unconverged fit passes only when the flagged NB2 size is its one fault" begin
    Y = _j3_Y("zinb_flat")
    fit = _j3_quiet(() -> fit_zinb_gllvm(Y; K = 1))
    @test !fit.converged && fit.size_flagged
    ci = confint(fit, Y)
    @test ci.boundary_terms == ["r"] && isnan(ci.se[end]) && all(isfinite, ci.se[1:(end - 1)])
    @test size(vcov(fit, Y), 1) == length(ci.se)
    # the same numbers from a fit that also failed for another reason
    @test_throws "did not converge" confint(_j3_with(fit; size_flagged = false), Y)
    @test_throws "did not converge" vcov(_j3_with(fit; size_flagged = false), Y)

    # A species with no count at all is its own fault (#1464), so the fit is refused.
    Y0 = copy(Y); Y0[1, :] .= 0
    bad = _j3_quiet(() -> fit_zinb_gllvm(Y0; K = 1))
    @test !bad.converged && !bad.size_flagged
    @test_throws "did not converge" confint(bad, Y0)

    # A converged fit is not flagged.
    ok = _j3_quiet(() -> fit_zinb_gllvm(_j3_Y("zinb_ok"); K = 1))
    @test ok.converged && !ok.size_flagged
end

@testset "a variational binomial fit is labelled and keeps its trials" begin
    rng = MersenneTwister(1475)
    N = rand(rng, 3:9, 4, 40)
    Y = [rand(rng, Binomial(N[t, s], 0.4)) for t in 1:4, s in 1:40]
    fit = fit_binomial_gllvm_va(Y; K = 1, N = N, iterations = 60)
    @test fit.variational && fit.trials == N
    @test predict(fit, Y) == predict(fit, Y; N = N)
    @test !fit_binomial_gllvm(Y; K = 1, N = N, iterations = 60).variational
end

@testset "a weighted per-variance fit warns about a constant trait too" begin
    rng = MersenneTwister(1568)
    Y = reshape([0.8, -0.6, 0.5, 0.7, -0.4], 5, 1) * randn(rng, 1, 60) .+ 0.5 .* randn(rng, 5, 60)
    Y[3, :] .= 2.0
    W = fill(2.0, 5, 60)
    GLLVModels._reset_unidentified_warnings!()
    logs = first(Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
        fit_gaussian_pervar_gllvm(Y; K = 1, weights = W, fixed_residual_sd = 0.5)
    end)
    @test any(l -> occursin("same value in every observed cell (row(s) 3 of Y)", string(l.message)), logs)
end

@testset "phylogenetic xlv fitters: several starts, then the zero-variance verdict" begin
    phy = GLLVModels.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    rng = MersenneTwister(11)
    X = reshape(collect(range(-1.0, 1.0; length = 30)), 30, 1)
    eta = 1.0 .+ reshape(0.4 .* randn(rng, 6), 6, 1) * (X * [0.5] .+ 0.4 .* randn(rng, 30))'
    Y = [rand(rng, Poisson(exp(eta[t, s]))) for t in 1:6, s in 1:30]
    fit = _j3_quiet(() -> GLLVModels._fit_phylo_poisson_xlv(Y, phy; K = 1, X_lv = X))
    @test fit.starts >= 1
    at_zero = GLLVModels._phylo_variance_at_zero(fit.sigma2_phy, phy)
    @test fit.converged == (fit.stop_reason === :converged)
    @test (fit.stop_reason === :boundary) == (fit.convergence.status === :boundary)
    fit.convergence.optimizer_finished && @test fit.converged == !at_zero
end
