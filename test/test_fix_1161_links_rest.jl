# Up-front link refusal for NB2, NB1, GP-1, Gamma, and Tweedie Laplace fitters (refs #1161).
using GLLVModels, Test, Random, Distributions
const GM = GLLVModels

function _issue1161_rest_data()
    rng = MersenneTwister(11)
    p, n = 4, 40
    L = [0.8, 0.4, -0.5, 0.3]
    z = randn(rng, n)
    η = [rand(rng) * 0.7 + 0.3 + 0.8 * L[j] * z[i] for j in 1:p, i in 1:n]
    Ynb2 = Matrix{Int}([rand(rng, NegativeBinomial(3, 3 / (3 + exp(x)))) for x in η])
    Ynb1 = Matrix{Int}([rand(rng, NegativeBinomial(exp(x), 0.5)) for x in η])
    Ygp1 = Matrix{Int}([rand(rng, Poisson(exp(x))) for x in η])
    Yγ = [rand(rng, Gamma(3, exp(x) / 3)) for x in η]
    tw = zeros(p, n)
    for j in 1:p, i in 1:n
        μ = exp(η[j, i])
        k = rand(rng, Poisson(μ^0.4 / 0.4))
        tw[j, i] = k > 0 ? sum(rand(rng, Gamma(0.4 / 0.6, 0.6 * μ^0.6), k)) : 0.0
    end
    return Ynb2, Ynb1, Ygp1, Yγ, tw
end

const _BOUNDED_BAD_LINKS = (GM.LogitLink(), GM.ProbitLink(), GM.CLogLogLink())
const _NON_LOG_LINKS = (
    GM.LogitLink(),
    GM.ProbitLink(),
    GM.CLogLogLink(),
    GM.IdentityLink(),
)

function _expect_log_link_only(f, family_label::AbstractString; bad_links = _NON_LOG_LINKS)
    for bad in bad_links
        err = try
            f(bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(family_label, err.msg)
        @test occursin(string(nameof(typeof(bad))), err.msg)
        @test occursin("LogLink", err.msg)
    end
end

@testset "issue 1161 rest: NB2 link check" begin
    Ynb2, _, _, _, _ = _issue1161_rest_data()
    _expect_log_link_only(bad -> fit_gllvm(Ynb2; family = GM.NegativeBinomial(), K = 1,
            disp_group = :species, link = bad), "NB2")
    @test fit_gllvm(Ynb2; family = GM.NegativeBinomial(), K = 1, disp_group = :species,
            link = GM.LogLink()).converged
    _expect_log_link_only(bad -> fit_nb_gllvm(Ynb2; K = 1, link = bad), "NB2"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_nb_gllvm(Ynb2; K = 1, link = GM.LogLink()).converged
    @test fit_nb_gllvm(Ynb2; K = 1, link = GM.IdentityLink()).converged
end

@testset "issue 1161 rest: NB1 link check" begin
    _, Ynb1, _, _, _ = _issue1161_rest_data()
    _expect_log_link_only(bad -> fit_gllvm(Ynb1; family = GM.NB1(), K = 1, link = bad), "NB1")
    @test fit_gllvm(Ynb1; family = GM.NB1(), K = 1, link = GM.LogLink()).converged
    _expect_log_link_only(bad -> fit_nb1_gllvm(Ynb1; K = 1, link = bad), "NB1"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_nb1_gllvm(Ynb1; K = 1, link = GM.IdentityLink()).converged
end

@testset "issue 1161 rest: GP-1 link check" begin
    _, _, Ygp1, _, _ = _issue1161_rest_data()
    α = 0.1
    _expect_log_link_only(bad -> fit_gllvm(Ygp1; family = GM.GeneralizedPoisson1(α), K = 1, link = bad),
        "GP-1"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_gllvm(Ygp1; family = GM.GeneralizedPoisson1(α), K = 1, link = GM.LogLink()).converged
    _expect_log_link_only(bad -> fit_gp1_gllvm(Ygp1; K = 1, link = bad), "GP-1"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_gp1_gllvm(Ygp1; K = 1, link = GM.IdentityLink()).converged
end

@testset "issue 1161 rest: Gamma link check" begin
    _, _, _, Yγ, _ = _issue1161_rest_data()
    _expect_log_link_only(bad -> fit_gllvm(Yγ; family = GM.Gamma(), K = 1, disp_group = :species, link = bad),
        "Gamma")
    @test fit_gllvm(Yγ; family = GM.Gamma(), K = 1, disp_group = :species, link = GM.LogLink()).converged
    _expect_log_link_only(bad -> fit_gamma_gllvm(Yγ; K = 1, link = bad), "Gamma"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_gamma_gllvm(Yγ; K = 1, link = GM.IdentityLink()).converged
end

@testset "issue 1161 rest: Tweedie link check" begin
    _, _, _, _, Ytw = _issue1161_rest_data()
    _expect_log_link_only(bad -> fit_tweedie_gllvm_grouped(Ytw; K = 1, power_group = :species, link = bad),
        "Tweedie")
    @test fit_tweedie_gllvm_grouped(Ytw; K = 1, power_group = :species, link = GM.LogLink()).converged
    _expect_log_link_only(bad -> fit_tweedie_gllvm(Ytw; K = 1, link = bad), "Tweedie"; bad_links = _BOUNDED_BAD_LINKS)
    @test fit_tweedie_gllvm(Ytw; K = 1, link = GM.IdentityLink()).converged
end

# Inverse-scale data, 1 / mean linear in the latent factor, means about 1 to 2.
@testset "issue 1161 rest: inverse link stays where the fit works" begin
    rng = MersenneTwister(7001)
    β = [0.5, 0.6, 0.8, 1.0]
    μ = 1 ./ max.(β .+ [0.12, 0.1, -0.12, 0.08] * randn(rng, 150)', 0.04)
    Yc = [rand(rng, NegativeBinomial(3, 3 / (3 + m))) for m in μ]
    Yg = [rand(rng, Gamma(3, m / 3)) for m in μ]
    inv_link = GM.InverseLink()
    for (fitter, Y) in ((fit_nb_gllvm, Yc), (fit_nb1_gllvm, Yc), (fit_gp1_gllvm, Yc),
                        (fit_gamma_gllvm, Yg))
        fit = fitter(Y; K = 1, link = inv_link)
        @test fit.converged
        @test maximum(abs, fit.β .- β) < 0.3
    end
    # Tweedie takes the link too, but does not converge on every data set.
    @test isfinite(fit_tweedie_gllvm(Yg; K = 1, link = inv_link).loglik)
end

# Grouped-dispersion fits take the log link only, whatever the curvature (item 7 of the owner's
# ruling of 25 December 2026). With hessian = :observed the other links never gave a finite fit;
# with hessian = :fisher they succeeded on some data sets and failed on others.
@testset "issue 1161 rest: grouped fits refuse the identity and inverse links" begin
    rng = MersenneTwister(5004)
    p, n = 4, 60
    μ = max.([5.0, 5.5, 6.0, 6.5] .+ [0.8, 0.6, -0.7, 0.5] * randn(rng, n)', 0.3)
    Yc = [rand(rng, NegativeBinomial(3, 3 / (3 + m))) for m in μ]
    Yg = [rand(rng, Gamma(3, m / 3)) for m in μ]
    X = randn(rng, p, n, 1)
    kw = (; K = 1, group = collect(1:p))
    links = (GM.IdentityLink(), GM.InverseLink())
    routes = (
        ("NB2", (l; h...) -> fit_nb_gllvm_grouped(Yc; kw..., link = l, h...)),
        ("NB2", (l; h...) -> fit_nb_gllvm_grouped_cov(Yc; X = X, kw..., link = l, h...)),
        ("NB1", (l; h...) -> fit_nb1_gllvm_grouped(Yc; kw..., link = l, h...)),
        ("NB1", (l; h...) -> fit_nb1_gllvm_grouped_cov(Yc; X = X, kw..., link = l, h...)),
        ("Gamma", (l; h...) -> fit_gamma_gllvm_grouped(Yg; kw..., link = l, h...)),
        ("Gamma", (l; h...) -> fit_gamma_gllvm_grouped_cov(Yg; X = X, kw..., link = l, h...)),
        ("Tweedie", (l; h...) -> fit_tweedie_gllvm_grouped(Yg; kw..., link = l, h...)),
    )
    for (label, f) in routes
        _expect_log_link_only(f, label; bad_links = links)
        for h in (:observed, :fisher)
            _expect_log_link_only(l -> f(l; hessian = h), label; bad_links = links)
        end
        # The curvature is not the reason: the log link works with hessian = :fisher.
        @test isfinite(f(GM.LogLink(); hessian = :fisher).loglik)
    end
    # Several starts, `fit_gllvm` and the quadrature routes end in the same check.
    _expect_log_link_only(l -> fit_nb_gllvm_grouped(Yc; kw..., link = l, n_init = 2), "NB2"; bad_links = links)
    for (label, fam, Y) in (("NB2", GM.NegativeBinomial(), Yc), ("NB1", GM.NB1(), Yc),
                            ("Gamma", GM.Gamma(), Yg), ("Tweedie", GM.TweedieED(1.0, 1.5), Yg))
        _expect_log_link_only(l -> fit_gllvm(Y; family = fam, K = 1, disp_group = :species, link = l,
            hessian = :fisher), label; bad_links = links)
    end
    for (label, fam, Y) in (("NB2", GM.NegativeBinomial(), Yc), ("Tweedie", GM.TweedieED(1.0, 1.5), Yg))
        _expect_log_link_only(l -> fit_gllvm(Y; family = fam, K = 1, disp_group = :species, link = l,
            aghq = 5), label; bad_links = links)
    end
end
