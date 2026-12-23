# fit_ordinal_gllvm_pertrait_cov must not depend on the units or origin of X (lane f8-25-1214).
#
# The fitter optimised γ on the raw covariate scale. With a covariate recorded in large
# units (mean 1500, sd 300) it stopped unconverged below the maximum that the same data
# reach with the covariate standardised (and that gllvmTMB reaches either way).
using Test, GLLVModels, LinearAlgebra

const _OCS = GLLVModels

# Small linear congruential generator, so the data do not depend on Julia's RNG stream.
mutable struct _OcsLCG; state::UInt64; end
function _ocs_unif!(g::_OcsLCG)
    g.state = (6364136223846793005 * g.state + 1442695040888963407) % UInt64
    return ((g.state >> 11) + 0.5) / 9007199254740992.0
end
_ocs_norm!(g::_OcsLCG) = sqrt(-2 * log(_ocs_unif!(g))) * cospi(2 * _ocs_unif!(g))

function _ocs_data(; p = 4, n = 150)
    g = _OcsLCG(0x00000000075bcd15)
    z = [_ocs_norm!(g) for _ in 1:n]
    x1 = [_ocs_norm!(g) for _ in 1:n]
    x2 = [_ocs_norm!(g) for _ in 1:n]
    β = [0.2, -0.1, 0.3, 0.0]; λ = [0.7, -0.5, 0.6, 0.4]
    cuts = [-0.9, 0.0, 0.9]
    Y = Matrix{Int}(undef, p, n)
    for i in 1:n, t in 1:p
        ystar = β[t] + λ[t] * z[i] + 0.5 * x1[i] - 0.4 * x2[i] + _ocs_norm!(g)
        Y[t, i] = 1 + count(<(ystar), cuts)
    end
    return Y, x1, x2
end

_ocs_design(p, cols...) = (n = length(cols[1]); X = zeros(p, n, length(cols));
                           for (j, c) in enumerate(cols), t in 1:p; X[t, :, j] .= c; end; X)
# Fixed part of the linear predictor, β_t + Σ_j X[t, i, j] γ_j.
_ocs_eta(fit, X) = fit.β .+ dropdims(sum(X .* reshape(fit.γ, 1, 1, :); dims = 3); dims = 3)

@testset "fit_ordinal_gllvm_pertrait_cov: equivariant to the units of X (f8-25-1214)" begin
    Y, x1, x2 = _ocs_data()
    p, n = size(Y)
    Xstd = _ocs_design(p, x1, x2)
    base = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xstd, K = 1, link = _OCS.ProbitLink())
    @test base.converged
    @test isfinite(base.loglik)

    @testset "second covariate as $scale * (x + $shift)" for (scale, shift) in
            ((300.0, 5.0), (1e4, 0.0), (1e-3, 2.0))
        Xraw = _ocs_design(p, x1, scale .* (x2 .+ shift))
        fit = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xraw, K = 1, link = _OCS.ProbitLink())
        @test fit.converged
        @test isapprox(fit.loglik, base.loglik; atol = 1e-4)
        @test isapprox(fit.γ[1], base.γ[1]; atol = 1e-3)
        @test isapprox(fit.γ[2] * scale, base.γ[2]; atol = 1e-3)
        @test maximum(abs.(_ocs_eta(fit, Xraw) .- _ocs_eta(base, Xstd))) < 5e-3
        @test isapprox(fit.τ, base.τ; atol = 5e-3)
        @test isapprox(abs.(fit.Λ), abs.(base.Λ); atol = 5e-3)
    end

    @testset "γ_fixed and a mask keep their meaning" begin
        Xraw = _ocs_design(p, x1, 300.0 .* (x2 .+ 5.0))
        f0 = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xstd, K = 1, link = _OCS.ProbitLink(),
                                                 γ_fixed = [true, false])
        f1 = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xraw, K = 1, link = _OCS.ProbitLink(),
                                                 γ_fixed = [true, false])
        @test f0.γ[1] == 0.0 && f1.γ[1] == 0.0
        @test f1.converged
        @test isapprox(f1.loglik, f0.loglik; atol = 1e-4)
        @test isapprox(f1.γ[2] * 300.0, f0.γ[2]; atol = 1e-3)

        mask = trues(p, n); mask[1, 3] = false; mask[2, 10] = false; mask[4, 77] = false
        Xm_std = copy(Xstd); Xm_raw = copy(Xraw)
        Xm_std[1, 3, :] .= NaN; Xm_raw[1, 3, :] .= NaN      # unobserved cells are not read
        m0 = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xm_std, K = 1, link = _OCS.ProbitLink(), mask = mask)
        m1 = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xm_raw, K = 1, link = _OCS.ProbitLink(), mask = mask)
        @test m0.converged && m1.converged
        @test isapprox(m1.loglik, m0.loglik; atol = 1e-4)
        @test isapprox(m1.γ[2] * 300.0, m0.γ[2]; atol = 1e-3)
    end

    @testset "_standardise_cov_design is an exact reparametrisation" begin
        X = _ocs_design(p, x1, 300.0 .* (x2 .+ 5.0), ones(n))
        obs = trues(p, n); obs[2, 5] = false
        Xs, centre, scale = _OCS._standardise_cov_design(X, obs)
        @test scale[3] == 1.0 && all(iszero, centre[:, 3]) && Xs[:, :, 3] == X[:, :, 3]   # constant column untouched
        @test isapprox(scale[2], 300.0 * sqrt(sum(abs2, x2 .- sum(x2) / n) / n); rtol = 0.05)
        γt = [0.3, -0.7, 0.2]; βt = [0.1, 0.2, 0.3, 0.4]
        γ = γt ./ scale; β = βt .- centre * γ
        lhs = β .+ dropdims(sum(X .* reshape(γ, 1, 1, :); dims = 3); dims = 3)
        rhs = βt .+ dropdims(sum(Xs .* reshape(γt, 1, 1, :); dims = 3); dims = 3)
        @test maximum(abs.(lhs .- rhs)) < 1e-9

        # Constant within every trait, at values whose running mean is off by rounding.
        Xt = zeros(p, n, 2)
        for t in 1:p
            Xt[t, :, 1] .= (0.1, 0.37, 2.3, 1.7)[t]
            Xt[t, :, 2] .= 0.1
        end
        for m in (n, 120)
            Xm = Xt[:, 1:m, :]
            Xms, cm, sm = _OCS._standardise_cov_design(Xm)
            @test sm == ones(2) && all(iszero, cm) && Xms == Xm
        end
    end

    @testset "trait-level covariate: estimates stay on the scale of the data" begin
        Xt = zeros(p, n, 1)
        for t in 1:p; Xt[t, :, 1] .= (0.1, 0.37, 2.3, 1.7)[t]; end
        fit = _OCS.fit_ordinal_gllvm_pertrait_cov(Y; X = Xt, K = 1, link = _OCS.ProbitLink())
        @test maximum(abs, fit.γ) < 1e3
        @test maximum(abs, fit.β) < 1e3
    end
end
