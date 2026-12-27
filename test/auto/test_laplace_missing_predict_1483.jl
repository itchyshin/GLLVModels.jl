# #1483: Laplace post-fit (`predict`, `fitted`, `getLV`) accepts `Matrix{Union{Missing, <:Real}}`
# (and `Matrix{Union{Missing, <:Integer}}`) by deriving the observation mask from `!ismissing.(Y)`,
# respecting any explicit `mask` (refusing masks that mark `missing` observed, #763), substituting
# domain-safe placeholders at unobserved entries, and still rejecting out-of-support non-missing
# observations cleanly.
using Test, GLLVModels, Random, Distributions

@testset "issue 1483: Laplace predict/fitted/getLV with missing entries in Ym" begin
    rng = MersenneTwister(1483)
    p, n = 4, 24
    λ = [0.6, -0.5, 0.4, 0.55]
    z = randn(rng, n)
    η = [0.4 + λ[t] * z[i] for t in 1:p, i in 1:n]

    miss_cells = [(1, 1), (2, 4), (4, 9)]
    function make_missing(Y, ::Type{T}) where {T}
        Ym = Matrix{Union{Missing, T}}(Y)
        for (t, i) in miss_cells
            Ym[t, i] = missing
        end
        return Ym
    end

    # GammaFit (and GammaGroupedFit)
    Y_gam = [rand(rng, Gamma(4.0, exp(η[t, i]) / 4.0)) for t in 1:p, i in 1:n]
    Ym_gam = make_missing(Y_gam, Float64)
    M_gam = .!ismissing.(Ym_gam)
    M_gam_extra = copy(M_gam); M_gam_extra[3, 5] = false
    Y_gam_alt = copy(Y_gam)
    for (t, i) in miss_cells
        Y_gam_alt[t, i] = 42.0
    end

    @testset "GammaFit" begin
        fit = fit_gllvm(Ym_gam; family = Gamma(), K = 1, iterations = 60)
        @test fit isa GammaFit
        pr = predict(fit, Ym_gam)
        pl = predict(fit, Ym_gam; type = :link)
        ft = fitted(fit, Ym_gam)
        lv = getLV(fit, Ym_gam)
        @test size(pr) == (p, n) && all(isfinite, pr) && all(>(0), pr)
        @test size(pl) == (p, n) && all(isfinite, pl)
        @test ft == pr
        @test size(lv) == (n, 1) && all(isfinite, lv)

        @test isapprox(pr, predict(fit, Y_gam; mask = M_gam); atol = 1e-12)
        @test isapprox(pr, predict(fit, Y_gam_alt; mask = M_gam); atol = 1e-12)
        @test isapprox(ft, fitted(fit, Y_gam; mask = M_gam); atol = 1e-12)
        @test isapprox(lv, getLV(fit, Y_gam; mask = M_gam); atol = 1e-12)
        @test isapprox(predict(fit, Ym_gam; mask = M_gam_extra),
                       predict(fit, Y_gam; mask = M_gam_extra); atol = 1e-12)
        @test_throws ArgumentError predict(fit, Ym_gam; mask = trues(p, n))

        for bad in (0.0, -1.0, NaN, Inf)
            Yb = copy(Ym_gam)
            Yb[1, 2] = bad
            @test_throws ArgumentError predict(fit, Yb)
            @test_throws ArgumentError fitted(fit, Yb)
            @test_throws ArgumentError getLV(fit, Yb)
        end
    end

    # BinomialFit (Int and whole-number Float64 missing matrices)
    Nmat = fill(10, p, n)
    Y_bin = [rand(rng, Binomial(Nmat[t, i], 1 / (1 + exp(-η[t, i])))) for t in 1:p, i in 1:n]
    Ym_bin = make_missing(Y_bin, Int)
    Ym_bin_f = make_missing(Float64.(Y_bin), Float64)
    M_bin = .!ismissing.(Ym_bin)
    M_bin_extra = copy(M_bin); M_bin_extra[3, 5] = false
    Y_bin_alt = copy(Y_bin)
    for (t, i) in miss_cells
        Y_bin_alt[t, i] = Nmat[t, i] - Y_bin_alt[t, i]
    end

    @testset "BinomialFit" begin
        fit = fit_gllvm(Ym_bin; family = Binomial(), K = 1, N = Nmat, iterations = 60)
        @test fit isa BinomialFit
        pr = predict(fit, Ym_bin; N = Nmat)
        pl = predict(fit, Ym_bin; type = :link, N = Nmat)
        ft = fitted(fit, Ym_bin; N = Nmat)
        lv = getLV(fit, Ym_bin; N = Nmat)
        @test size(pr) == (p, n) && all(isfinite, pr) && all(x -> 0 < x < 1, pr)
        @test size(pl) == (p, n) && all(isfinite, pl)
        @test ft == pr
        @test size(lv) == (n, 1) && all(isfinite, lv)

        @test isapprox(pr, predict(fit, Y_bin; N = Nmat, mask = M_bin); atol = 1e-12)
        @test isapprox(pr, predict(fit, Y_bin_alt; N = Nmat, mask = M_bin); atol = 1e-12)
        @test isapprox(pr, predict(fit, Ym_bin_f; N = Nmat); atol = 1e-12)
        @test isapprox(ft, fitted(fit, Y_bin; N = Nmat, mask = M_bin); atol = 1e-12)
        @test isapprox(lv, getLV(fit, Y_bin; N = Nmat, mask = M_bin); atol = 1e-12)
        @test isapprox(predict(fit, Ym_bin; N = Nmat, mask = M_bin_extra),
                       predict(fit, Y_bin; N = Nmat, mask = M_bin_extra); atol = 1e-12)
        @test_throws ArgumentError predict(fit, Ym_bin; N = Nmat, mask = trues(p, n))

        # Omitting N when observed counts exceed 1 must still error
        @test_throws ArgumentError predict(fit, Ym_bin)

        for bad in (-1, 11)
            Yb = copy(Ym_bin)
            Yb[1, 2] = bad
            @test_throws ArgumentError predict(fit, Yb; N = Nmat)
            @test_throws ArgumentError getLV(fit, Yb; N = Nmat)
        end
        for bad in (1.5, -1.0, 11.0, NaN, Inf)
            Yb = copy(Ym_bin_f)
            Yb[1, 2] = bad
            @test_throws ArgumentError predict(fit, Yb; N = Nmat)
            @test_throws ArgumentError getLV(fit, Yb; N = Nmat)
        end
    end

    # Count datasets for Poisson, NB, NB1, GP1, NBGrouped, NB1Grouped
    Y_cnt = [rand(rng, Poisson(exp(0.6 + η[t, i]))) for t in 1:p, i in 1:n]
    Ym_cnt = make_missing(Y_cnt, Int)
    Ym_cnt_f = make_missing(Float64.(Y_cnt), Float64)
    M_cnt = .!ismissing.(Ym_cnt)
    M_cnt_extra = copy(M_cnt); M_cnt_extra[3, 5] = false
    Y_cnt_alt = copy(Y_cnt)
    for (t, i) in miss_cells
        Y_cnt_alt[t, i] = Y_cnt_alt[t, i] + 17
    end

    @testset "PoissonFit" begin
        fit = fit_gllvm(Ym_cnt; family = Poisson(), K = 1, iterations = 60)
        @test fit isa PoissonFit
        pr = predict(fit, Ym_cnt)
        pl = predict(fit, Ym_cnt; type = :link)
        ft = fitted(fit, Ym_cnt)
        lv = getLV(fit, Ym_cnt)
        @test size(pr) == (p, n) && all(isfinite, pr) && all(>(0), pr)
        @test size(pl) == (p, n) && all(isfinite, pl)
        @test ft == pr
        @test size(lv) == (n, 1) && all(isfinite, lv)

        @test isapprox(pr, predict(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(pr, predict(fit, Y_cnt_alt; mask = M_cnt); atol = 1e-12)
        @test isapprox(pr, predict(fit, Ym_cnt_f); atol = 1e-12)
        @test isapprox(ft, fitted(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(lv, getLV(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(predict(fit, Ym_cnt; mask = M_cnt_extra),
                       predict(fit, Y_cnt; mask = M_cnt_extra); atol = 1e-12)
        @test_throws ArgumentError predict(fit, Ym_cnt; mask = trues(p, n))

        Yb_int = copy(Ym_cnt); Yb_int[1, 2] = -1
        @test_throws ArgumentError predict(fit, Yb_int)
        @test_throws ArgumentError getLV(fit, Yb_int)
        for bad in (1.5, -1.0, NaN, Inf)
            Yb = copy(Ym_cnt_f); Yb[1, 2] = bad
            @test_throws ArgumentError predict(fit, Yb)
            @test_throws ArgumentError getLV(fit, Yb)
        end
    end

    @testset "NBFit" begin
        fit = fit_gllvm(Ym_cnt; family = NegativeBinomial(), K = 1, iterations = 60)
        @test fit isa NBFit
        pr = predict(fit, Ym_cnt)
        pl = predict(fit, Ym_cnt; type = :link)
        ft = fitted(fit, Ym_cnt)
        lv = getLV(fit, Ym_cnt)
        @test size(pr) == (p, n) && all(isfinite, pr) && all(>(0), pr)
        @test size(pl) == (p, n) && all(isfinite, pl)
        @test ft == pr
        @test size(lv) == (n, 1) && all(isfinite, lv)

        @test isapprox(pr, predict(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(pr, predict(fit, Y_cnt_alt; mask = M_cnt); atol = 1e-12)
        @test isapprox(pr, predict(fit, Ym_cnt_f); atol = 1e-12)
        @test isapprox(ft, fitted(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(lv, getLV(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
        @test isapprox(predict(fit, Ym_cnt; mask = M_cnt_extra),
                       predict(fit, Y_cnt; mask = M_cnt_extra); atol = 1e-12)
        @test_throws ArgumentError predict(fit, Ym_cnt; mask = trues(p, n))

        Yb_int = copy(Ym_cnt); Yb_int[1, 2] = -1
        @test_throws ArgumentError predict(fit, Yb_int)
        @test_throws ArgumentError getLV(fit, Yb_int)
        for bad in (1.5, -1.0, NaN, Inf)
            Yb = copy(Ym_cnt_f); Yb[1, 2] = bad
            @test_throws ArgumentError predict(fit, Yb)
            @test_throws ArgumentError getLV(fit, Yb)
        end
    end

    @testset "Other Laplace count fits (NB1, GP1, NBGrouped, NB1Grouped)" begin
        count_fits = (
            ("NB1Fit", fit_nb1_gllvm(Ym_cnt; K = 1, iterations = 40)),
            ("GP1Fit", fit_gp1_gllvm(Ym_cnt; K = 1, iterations = 40)),
            ("NBGroupedFit", fit_gllvm(Ym_cnt; family = NegativeBinomial(), K = 1, disp_group = :species, iterations = 40)),
            ("NB1GroupedFit", fit_gllvm(Ym_cnt; family = NB1(), K = 1, iterations = 40)),
        )
        for (label, fit) in count_fits
            @testset "$label" begin
                pr = predict(fit, Ym_cnt)
                @test size(pr) == (p, n) && all(isfinite, pr)
                @test fitted(fit, Ym_cnt) == pr
                @test isapprox(pr, predict(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
                @test isapprox(pr, predict(fit, Ym_cnt_f); atol = 1e-12)
                @test isapprox(getLV(fit, Ym_cnt), getLV(fit, Y_cnt; mask = M_cnt); atol = 1e-12)
                @test_throws ArgumentError predict(fit, Ym_cnt; mask = trues(p, n))
                Yb_neg = copy(Ym_cnt); Yb_neg[1, 2] = -1
                @test_throws ArgumentError predict(fit, Yb_neg)
                Yb_frac = copy(Ym_cnt_f); Yb_frac[1, 2] = 1.5
                @test_throws ArgumentError predict(fit, Yb_frac)
            end
        end
    end

    @testset "Other Laplace continuous fits (Beta, BetaGrouped, GammaGrouped, Exponential, Tweedie, TweedieGrouped)" begin
        Y_beta = [clamp(rand(rng, Beta(4.0 * (1 / (1 + exp(-η[t, i]))), 4.0 * (1 - 1 / (1 + exp(-η[t, i]))))), 1e-3, 1 - 1e-3) for t in 1:p, i in 1:n]
        Ym_beta = make_missing(Y_beta, Float64)
        M_beta = .!ismissing.(Ym_beta)

        Y_tw = [rand(rng) < 0.25 ? 0.0 : rand(rng, Gamma(2.0, 1.5)) for t in 1:p, i in 1:n]
        Ym_tw = make_missing(Y_tw, Float64)
        M_tw = .!ismissing.(Ym_tw)

        real_cases = (
            ("BetaFit", fit_beta_gllvm(Ym_beta; K = 1, iterations = 40), Y_beta, Ym_beta, M_beta, (0.0, 1.0, NaN)),
            ("BetaGroupedFit", fit_gllvm(Ym_beta; family = Beta(), K = 1, iterations = 40), Y_beta, Ym_beta, M_beta, (0.0, 1.0, NaN)),
            ("GammaGroupedFit", fit_gllvm(Ym_gam; family = Gamma(), K = 1, disp_group = :species, iterations = 40), Y_gam, Ym_gam, M_gam, (0.0, -1.0, NaN)),
            ("ExponentialFit", fit_exponential_gllvm(Ym_gam; K = 1, iterations = 40), Y_gam, Ym_gam, M_gam, (0.0, -1.0, NaN)),
            ("TweedieFit", fit_tweedie_gllvm(Ym_tw; K = 1, iterations = 40), Y_tw, Ym_tw, M_tw, (-0.5, NaN, Inf)),
            ("TweedieGroupedFit", fit_tweedie_gllvm_grouped(Ym_tw; K = 1, iterations = 40), Y_tw, Ym_tw, M_tw, (-0.5, NaN, Inf)),
        )
        for (label, fit, Yc, Ym, M, bads) in real_cases
            @testset "$label" begin
                pr = predict(fit, Ym)
                @test size(pr) == (p, n) && all(isfinite, pr)
                @test fitted(fit, Ym) == pr
                @test isapprox(pr, predict(fit, Yc; mask = M); atol = 1e-12)
                @test isapprox(getLV(fit, Ym), getLV(fit, Yc; mask = M); atol = 1e-12)
                @test_throws ArgumentError predict(fit, Ym; mask = trues(p, n))
                for bad in bads
                    Yb = copy(Ym); Yb[1, 2] = bad
                    @test_throws ArgumentError predict(fit, Yb)
                    @test_throws ArgumentError getLV(fit, Yb)
                end
            end
        end
    end
end
