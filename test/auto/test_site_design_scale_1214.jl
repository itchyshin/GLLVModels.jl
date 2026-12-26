# fit_rrr_gllvm, fit_constrained_gllvm and fit_fourthcorner_gllvm must not depend on the
# units or origin of the site covariates (lane f8-25-1214).
#
# The three fitters searched over their covariate coefficients on the raw scale of the
# design. With a covariate recorded in large units the L-BFGS search stopped below the
# maximum, and at a scale of 1e5 it reported `converged = true` there.
using Test, GLLVModels, LinearAlgebra

const _SDS = GLLVModels

# Small linear congruential generator, so the data do not depend on Julia's RNG stream.
mutable struct _SdsLCG; state::UInt64; end
function _sds_unif!(g::_SdsLCG)
    g.state = (6364136223846793005 * g.state + 1442695040888963407) % UInt64
    return ((g.state >> 11) + 0.5) / 9007199254740992.0
end
_sds_norm!(g::_SdsLCG) = sqrt(-2 * log(_sds_unif!(g))) * cospi(2 * _sds_unif!(g))
function _sds_pois!(g::_SdsLCG, λ)
    L = exp(-λ); k = 0; q = 1.0
    while true
        q *= _sds_unif!(g)
        q <= L && return k
        k += 1
    end
end

function _sds_data(; p = 5, n = 120)
    g = _SdsLCG(0x00000000075bcd15)
    z = [_sds_norm!(g) for _ in 1:n]
    x = [_sds_norm!(g) for _ in 1:n]
    x2 = [_sds_norm!(g) for _ in 1:n]
    β = [1.0, 0.5, 0.2, 0.8, 0.4]; λ = [0.5, -0.4, 0.3, 0.2, -0.3]
    tr = [0.5, -1.0, 0.2, 1.3, -0.7]
    Y = [_sds_pois!(g, exp(β[t] + λ[t] * (0.6 * z[i] + 0.5 * x[i]) + 0.15 * tr[t] * x2[i]))
         for t in 1:p, i in 1:n]
    return Y, x, x2, tr
end

const _SDS_SCALES = ((300.0, 5.0), (1e3, 0.0), (1e5, 0.0))

@testset "site-design fitters: equivariant to the units of the covariates (f8-25-1214)" begin
    Y, x, x2, tr = _sds_data()
    p, n = size(Y)
    X0 = hcat(x, x2)

    @testset "_standardise_site_design" begin
        X = hcat(300.0 .* (x .+ 5.0), x2, fill(2.0, n))
        Xs, m, s = _SDS._standardise_site_design(X)
        @test isapprox(Xs .* s' .+ m', X; rtol = 1e-12)
        @test all(abs.(sum(Xs[:, 1:2]; dims = 1)) .< 1e-9)
        @test isapprox(vec(sum(abs2, Xs[:, 1:2]; dims = 1)) ./ n, [1.0, 1.0]; rtol = 1e-10)
        @test m[3] == 0.0 && s[3] == 1.0 && Xs[:, 3] == X[:, 3]        # constant column untouched
        # Constants whose computed mean is off by a rounding unit are left untouched too.
        for (c, nc) in ((0.7, 100), (0.1, 120), (2.7, 100))
            Xc = hcat(x[1:nc], fill(c, nc))
            Xcs, mc, sc = _SDS._standardise_site_design(Xc)
            @test mc[2] == 0.0 && sc[2] == 1.0 && Xcs[:, 2] == Xc[:, 2]
            @test sc[1] != 1.0
        end
        Ts, mt, st = _SDS._standardise_site_design(reshape(1e4 .* tr, p, 1); centre = false)
        @test mt == [0.0] && isapprox(Ts .* st[1], 1e4 .* tr; rtol = 1e-12)
        Xn = copy(X); Xn[7, 1] = NaN
        Xns, _, _ = _SDS._standardise_site_design(Xn)
        @test isnan(Xns[7, 1]) && all(isfinite, Xns[setdiff(1:n, 7), 1])
    end

    @testset "fit_rrr_gllvm" begin
        base = _SDS.fit_rrr_gllvm(Y; family = _SDS.Poisson(), X = X0, K = 1)
        @test base.converged
        @testset "first covariate as $scale * (x + $shift)" for (scale, shift) in _SDS_SCALES
            X = hcat(scale .* (x .+ shift), x2)
            fit = _SDS.fit_rrr_gllvm(Y; family = _SDS.Poisson(), X = X, K = 1)
            @test fit.converged
            @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
            # Same linear predictor β + Λ B' x at every site.
            @test maximum(abs.((fit.β .+ fit.Λ * (fit.B' * X')) .- (base.β .+ base.Λ * (base.B' * X0')))) < 1e-2
        end
    end

    @testset "constant column 0.7: coefficients stay on the scale of the data" begin
        Xc = hcat(x[1:100], fill(0.7, 100)); Yc = Y[:, 1:100]
        for fit in (_SDS.fit_rrr_gllvm(Yc; family = _SDS.Poisson(), X = Xc, K = 1),
                    _SDS.fit_constrained_gllvm(Yc; family = _SDS.Poisson(), X = Xc, K = 1))
            @test maximum(abs, fit.β) < 1e3
            @test maximum(abs, fit.B) < 1e3
        end
        fit4 = _SDS.fit_fourthcorner_gllvm(Yc; family = _SDS.Poisson(), Xenv = Xc,
                                           TR = reshape(tr, p, 1), K = 1)
        @test maximum(abs, fit4.β) < 1e3
        @test maximum(abs, fit4.C) < 1e3
    end

    @testset "fit_constrained_gllvm" begin
        base = _SDS.fit_constrained_gllvm(Y; family = _SDS.Poisson(), X = X0, K = 1)
        @test base.converged
        @testset "first covariate as $scale * (x + $shift)" for (scale, shift) in _SDS_SCALES
            X = hcat(scale .* (x .+ shift), x2)
            fit = _SDS.fit_constrained_gllvm(Y; family = _SDS.Poisson(), X = X, K = 1)
            @test fit.converged
            @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
            @test maximum(abs.((fit.β .+ fit.Λ * (fit.B' * X')) .- (base.β .+ base.Λ * (base.B' * X0')))) < 1e-2
        end
    end

    @testset "fit_fourthcorner_gllvm" begin
        TR0 = reshape(tr, p, 1)
        base = _SDS.fit_fourthcorner_gllvm(Y; family = _SDS.Poisson(), Xenv = X0, TR = TR0, K = 1)
        @test base.converged
        eta0 = base.β .+ TR0 * base.C' * X0'
        @testset "Xenv[:, 1] as $scale * (x + $shift), TR times $trscale" for (scale, shift, trscale) in
                ((300.0, 5.0, 1.0), (1e3, 0.0, 1.0), (1e5, 0.0, 1.0), (1.0, 0.0, 1e4), (300.0, 5.0, 1e4))
            X = hcat(scale .* (x .+ shift), x2); TR = trscale .* TR0
            fit = _SDS.fit_fourthcorner_gllvm(Y; family = _SDS.Poisson(), Xenv = X, TR = TR, K = 1)
            @test fit.converged
            @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
            @test maximum(abs.((fit.β .+ TR * fit.C' * X') .- eta0)) < 1e-2
        end
        mask = trues(p, n); mask[2, 9] = false; mask[5, 60] = false
        m0 = _SDS.fit_fourthcorner_gllvm(Y; family = _SDS.Poisson(), Xenv = X0, TR = TR0, K = 1, mask = mask)
        m1 = _SDS.fit_fourthcorner_gllvm(Y; family = _SDS.Poisson(), Xenv = hcat(300.0 .* (x .+ 5.0), x2),
                                         TR = TR0, K = 1, mask = mask)
        @test m0.converged && m1.converged
        @test isapprox(m1.loglik, m0.loglik; atol = 1e-4)
    end
end
