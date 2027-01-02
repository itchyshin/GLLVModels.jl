# fit_gllvm_speciescov and fit_zib_gllvm_cov must not depend on the units or origin of X
# (lane f8-25-1214; same defect and same remedy as test_ordinal_cov_scale_1214.jl).
using Test, GLLVModels, LinearAlgebra

const _CSS = GLLVModels

# Small linear congruential generator, so the data do not depend on Julia's RNG stream.
mutable struct _CssLCG; state::UInt64; end
function _css_unif!(g::_CssLCG)
    g.state = (6364136223846793005 * g.state + 1442695040888963407) % UInt64
    return ((g.state >> 11) + 0.5) / 9007199254740992.0
end
_css_norm!(g::_CssLCG) = sqrt(-2 * log(_css_unif!(g))) * cospi(2 * _css_unif!(g))
function _css_pois!(g::_CssLCG, λ)
    L = exp(-λ); k = 0; q = 1.0
    while true
        q *= _css_unif!(g)
        q <= L && return k
        k += 1
    end
end

function _css_data(; p = 4, n = 120, trials = 6)
    g = _CssLCG(0x00000000075bcd15)
    z = [_css_norm!(g) for _ in 1:n]
    x = [_css_norm!(g) for _ in 1:n]
    β = [1.0, 0.5, 0.2, 0.8]; λ = [0.5, -0.4, 0.3, 0.2]; b = [0.3, -0.2, 0.4, 0.1]
    Yc = [_css_pois!(g, exp(β[t] + λ[t] * z[i] + b[t] * x[i])) for t in 1:p, i in 1:n]
    Yz = [_css_unif!(g) < 0.25 ? 0 :
          count(_ -> _css_unif!(g) < 1 / (1 + exp(-(β[t] - 0.8 + λ[t] * z[i] + 0.5 * x[i]))), 1:trials)
          for t in 1:p, i in 1:n]
    return Yc, Yz, x, trials
end

_css_design(p, v) = (X = zeros(p, length(v), 1); for t in 1:p; X[t, :, 1] .= v; end; X)
const _CSS_SCALES = ((300.0, 5.0), (1e4, 0.0), (1e6, 50.0))

@testset "covariate fitters: equivariant to the units of X (f8-25-1214)" begin
    Yc, Yz, x, trials = _css_data()
    p, n = size(Yc)
    Xstd = _css_design(p, x)

    @testset "fit_gllvm_speciescov, $(nameof(typeof(family)))" for family in
            (_CSS.Poisson(), _CSS.NegativeBinomial())
        # The counts are Poisson, so the NB2 size ends above 1e6 whatever the units of X, and
        # the fit says so (refs #2020).
        settled(fit) = family isa _CSS.Poisson ? fit.converged :
                       (!fit.converged && fit.dispersion > 1e6)
        base = _CSS.fit_gllvm_speciescov(Yc; family = family, X = Xstd, K = 1)
        @test settled(base)
        @testset "X as $scale * (x + $shift)" for (scale, shift) in _CSS_SCALES
            Xraw = _css_design(p, scale .* (x .+ shift))
            fit = _CSS.fit_gllvm_speciescov(Yc; family = family, X = Xraw, K = 1)
            @test settled(fit)
            @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
            @test isapprox(fit.B .* scale, base.B; atol = 2e-3)
            # Same fixed part of the linear predictor, β_t + B[t, 1] X[t, i, 1].
            @test maximum(abs.((fit.β .+ fit.B[:, 1] .* Xraw[:, :, 1]) .-
                               (base.β .+ base.B[:, 1] .* Xstd[:, :, 1]))) < 1e-2
        end
    end

    @testset "fit_gllvm_speciescov with a mask" begin
        mask = trues(p, n); mask[1, 4] = false; mask[3, 50] = false
        Xraw = _css_design(p, 300.0 .* (x .+ 5.0))
        Xm_std = copy(Xstd); Xm_raw = copy(Xraw)
        Xm_std[1, 4, 1] = NaN; Xm_raw[1, 4, 1] = NaN       # unobserved cells are not read
        m0 = _CSS.fit_gllvm_speciescov(Yc; family = _CSS.Poisson(), X = Xm_std, K = 1, mask = mask)
        m1 = _CSS.fit_gllvm_speciescov(Yc; family = _CSS.Poisson(), X = Xm_raw, K = 1, mask = mask)
        @test m0.converged && m1.converged
        @test isapprox(m1.loglik, m0.loglik; atol = 1e-4)
        @test isapprox(m1.B .* 300.0, m0.B; atol = 2e-3)
    end

    @testset "fit_zib_gllvm_cov" begin
        base = _CSS.fit_zib_gllvm_cov(Yz; X = Xstd, K = 1, N = trials)
        @test base.converged
        @testset "X as $scale * (x + $shift)" for (scale, shift) in _CSS_SCALES
            Xraw = _css_design(p, scale .* (x .+ shift))
            fit = _CSS.fit_zib_gllvm_cov(Yz; X = Xraw, K = 1, N = trials)
            @test fit.converged
            @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
            @test isapprox(fit.γz .* scale, base.γz; atol = 2e-3)
            @test isapprox(fit.γc .* scale, base.γc; atol = 2e-3)
            @test maximum(abs.((fit.βc .+ fit.γc[1] .* Xraw[:, :, 1]) .-
                               (base.βc .+ base.γc[1] .* Xstd[:, :, 1]))) < 1e-2
            @test maximum(abs.((fit.βz .+ fit.γz[1] .* Xraw[:, :, 1]) .-
                               (base.βz .+ base.γz[1] .* Xstd[:, :, 1]))) < 1e-2
        end
        f0 = _CSS.fit_zib_gllvm_cov(Yz; X = Xstd, K = 1, N = trials, γ_fixed = [true])
        f1 = _CSS.fit_zib_gllvm_cov(Yz; X = _css_design(p, 1e4 .* x), K = 1, N = trials, γ_fixed = [true])
        @test f0.γc == [0.0] && f1.γc == [0.0] && f1.γz == [0.0]
        @test isapprox(f1.loglik, f0.loglik; atol = 1e-8)
    end

    # Constant within every trait, at values whose running mean is off by rounding.
    # fit_gllvm_speciescov now refuses trait-constant covariates as collinear with the
    # per-trait intercepts (#1150); fit_zib_gllvm_cov keeps estimates on the data scale.
    @testset "trait-level covariate: estimates stay on the scale of the data" begin
        Xt = zeros(p, n, 1)
        for t in 1:p; Xt[t, :, 1] .= (0.1, 0.37, 2.3, 1.7)[t]; end
        @test_throws ArgumentError _CSS.fit_gllvm_speciescov(Yc; family = _CSS.Poisson(), X = Xt, K = 1)
        fz = _CSS.fit_zib_gllvm_cov(Yz; X = Xt, K = 1, N = trials)
        @test maximum(abs, fz.γc) < 1e3 && maximum(abs, fz.βc) < 1e3
        @test maximum(abs, fz.γz) < 1e3 && maximum(abs, fz.βz) < 1e3
    end
end
