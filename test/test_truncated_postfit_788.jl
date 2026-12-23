using GLLVModels, Test, Random, Distributions, Statistics
const GM = GLLVModels

# #788: the zero-truncated count fits (TruncatedPoissonFit, TruncatedNegBin2Fit,
# TruncatedNegBin2PerTraitFit) accepted `offset` at fit time but kept none and had no getLV /
# predict / residuals. They now store the training offset (`fit.offset`) and have the three
# post-fit methods, with the same offset semantics as PoissonFit / NBFit: the default call uses the
# stored training offset, an explicit `offset =` overrides it.
#
# Response scale: `predict(...; type = :response)` is exp(eta), the same as gllvmTMB's
# predict(type = "response") for truncated_poisson / truncated_nbinom2 (its inverse-link rule is
# exp(eta) for every log-link family). `type = :mean` is the zero-truncated mean E[y | y >= 1].

function _ztcount_data(rng, p, n, K; r = nothing)
    O = 0.6 .* randn(rng, p, n)
    Λt = 0.5 .* randn(rng, p, K); Zt = randn(rng, n, K)
    η = 0.8 .+ O .+ Λt * Zt'
    function draw(μ, rt)
        while true
            y = rt === nothing ? rand(rng, Poisson(μ)) :
                rand(rng, NegativeBinomial(rt, rt / (rt + μ)))
            y >= 1 && return y
        end
    end
    Y = [draw(exp(η[t, s]), r === nothing ? nothing : (r isa AbstractVector ? r[t] : r))
         for t in 1:p, s in 1:n]
    return Y, O
end

p, n, K = 5, 50, 1
rng = MersenneTwister(78801)
Yp, Op = _ztcount_data(rng, p, n, K)
Yn, On = _ztcount_data(rng, p, n, K; r = 3.0)
Yt, Ot = _ztcount_data(rng, p, n, K; r = [2.0, 3.0, 4.0, 5.0, 6.0])

fits = Dict(
    "TruncatedPoissonFit" => (fit_truncated_poisson_gllvm(Yp; K = K, offset = Op),
                              fit_truncated_poisson_gllvm(Yp; K = K), Yp, Op),
    "TruncatedNegBin2Fit" => (fit_truncated_nbinom2_gllvm(Yn; K = K, offset = On),
                              fit_truncated_nbinom2_gllvm(Yn; K = K), Yn, On),
    "TruncatedNegBin2PerTraitFit" => (fit_truncated_nbinom2_gllvm_pertrait(Yt; K = K, offset = Ot),
                                      fit_truncated_nbinom2_gllvm_pertrait(Yt; K = K), Yt, Ot),
)

# zero-truncated mean by hand: mu / (1 - P(0))
_p0(::TruncatedPoissonFit, μ, t) = exp(-μ)
_p0(f::TruncatedNegBin2Fit, μ, t) = (f.r / (f.r + μ))^f.r
_p0(f::TruncatedNegBin2PerTraitFit, μ, t) = (f.r[t] / (f.r[t] + μ))^f.r[t]

@testset "zero-truncated count post-fit methods and stored offset (#788)" begin
    for name in sort(collect(keys(fits)))
        f, f0, Y, O = fits[name]
        @testset "$name" begin
            @test f isa getfield(GM, Symbol(name))
            # stored offset: the matrix it was trained with; `nothing` when none was given
            @test f.offset == O
            @test f0.offset === nothing

            # getLV: n x K, finite; default (stored) == explicit offset = O, differs from zero
            Z = getLV(f, Y; rotate = false)
            @test size(Z) == (n, K)
            @test all(isfinite, Z)
            @test Z == getLV(f, Y; rotate = false, offset = O)
            @test maximum(abs, Z .- getLV(f, Y; rotate = false, offset = zeros(p, n))) > 1e-3
            @test size(getLV(f, Y)) == (n, K)          # rotate = true default

            # predict: link = beta + O + Lambda z (hand), default == explicit O, != zero offset
            η = predict(f, Y; type = :link)
            @test size(η) == (p, n)
            @test η ≈ f.β .+ O .+ f.Λ * Z' atol = 1e-10
            @test η == predict(f, Y; type = :link, offset = O)
            @test maximum(abs, η .- predict(f, Y; type = :link, offset = zeros(p, n))) > 1e-3

            # response = exp(eta) (gllvmTMB predict(type = "response")); mean = truncated mean
            @test predict(f, Y; type = :response) ≈ exp.(η) rtol = 1e-12
            @test predict(f, Y) == predict(f, Y; type = :response)
            M = predict(f, Y; type = :mean)
            Mhand = [exp(η[t, s]) / (1 - _p0(f, exp(η[t, s]), t)) for t in 1:p, s in 1:n]
            # the textbook (r/(r+mu))^r loses digits when a trait's r runs to the Poisson limit
            @test M ≈ Mhand rtol = 1e-6
            @test all(M .> exp.(η))                     # truncation raises the mean
            @test all(M .> 1)                           # and a zero-truncated mean exceeds 1
            @test_throws ArgumentError predict(f, Y; type = :nonsense)

            # training offset does not apply to a different-size Y without an explicit offset
            Ynew = Y[:, 1:10]
            @test_throws ArgumentError predict(f, Ynew)
            @test size(predict(f, Ynew; offset = O[:, 1:10])) == (p, 10)
            # a fit without an offset needs none
            @test size(predict(f0, Ynew; type = :link)) == (p, 10)

            # residuals: right shape, finite, reproducible under a fixed rng, pearson deterministic
            R = residuals(f, Y; rng = MersenneTwister(1))
            @test size(R) == (p, n)
            @test all(isfinite, R)
            @test R == residuals(f, Y; rng = MersenneTwister(1))
            @test R == residuals(f, Y; rng = MersenneTwister(1), offset = O)
            Rp = residuals(f, Y; type = :pearson)
            @test size(Rp) == (p, n) && all(isfinite, Rp)
            @test Rp == residuals(f, Y; type = :pearson, offset = O)
            @test_throws ArgumentError residuals(f, Y; type = :nonsense)
        end
    end
end

@testset "new units with a trait that was not measured (#788)" begin
    for (name, (_, fit0, Y, _)) in fits
        @testset "$name" begin
            M = trues(p, n); M[2, 1] = false
            Y1 = Y[:, 1:1]; m1 = M[:, 1:1]
            @test getLV(fit0, Y1; mask = m1, rotate = false) ≈
                  getLV(fit0, Y; mask = M, rotate = false)[1:1, :]
            @test predict(fit0, Y1; mask = m1) ≈ predict(fit0, Y; mask = M)[:, 1:1]
            for type in (:pearson, :dunnsmyth)
                R1 = residuals(fit0, Y1; mask = m1, type = type, rng = MersenneTwister(1))
                @test isnan(R1[2, 1]) && count(isnan, R1) == 1
            end
        end
    end
end

@testset "truncated fits through extract_latent_scores / ordination (#788)" begin
    for name in sort(collect(keys(fits)))
        f, _, Y, O = fits[name]
        # plain dispatch bucket: getLV(fit, Y; rotate = false), the stored offset used by default
        z = extract_latent_scores(f, Y)
        @test z == getLV(f, Y; rotate = false)
        @test size(z) == (n, K)
        @test extract_latent_scores(f, Y; offset = O) == z
        @test extract_latent_scores(f, Y; level = :unit_obs) === nothing
        ord = ordination(f, Y)
        @test size(ord.sites) == (n, K) && size(ord.species) == (p, K)
        @test extract_ordination(f, Y; rotate = false).sites == z
        @test rotation(f) isa AbstractMatrix
        @test getLoadings(f; rotate = false) == f.Λ
        @test size(getLV(f, Y; rotate = true)) == (n, K)
        @test isfinite(aic(f)) && isfinite(loglikelihood(f))
    end
end

@testset "positional constructors without the offset field still work (#788)" begin
    f, = fits["TruncatedPoissonFit"]
    g = TruncatedPoissonFit(f.β, f.Λ, f.link, f.loglik, f.converged, f.iterations, f.theta_packed)
    @test g.offset === nothing
    f, = fits["TruncatedNegBin2Fit"]
    g = TruncatedNegBin2Fit(f.β, f.Λ, f.r, f.link, f.loglik, f.converged, f.iterations,
                            f.theta_packed, f.min_site_eigen)
    @test g.offset === nothing && g.hessian === :observed
    g = TruncatedNegBin2Fit(f.β, f.Λ, f.r, f.link, f.loglik, f.converged, f.iterations,
                            f.theta_packed, f.min_site_eigen, :fisher)
    @test g.offset === nothing && g.hessian === :fisher
    f, = fits["TruncatedNegBin2PerTraitFit"]
    g = TruncatedNegBin2PerTraitFit(f.β, f.Λ, f.r, f.link, f.loglik, f.converged, f.iterations,
                                    f.theta_packed)
    @test g.offset === nothing && g.hessian === :observed
end

@testset "zero-truncated Dunn-Smyth helper (#788)" begin
    # Hand check: for y = 2 under zero-truncated Poisson(mu), u = F(1) + (F(2) - F(1)) v with
    # F(k) = (P(Y <= k) - P(0)) / (1 - P(0)).
    μ = 1.7; d = Poisson(μ)
    pm(k) = pdf(d, k)
    F(k) = k < 1 ? 0.0 : sum(pm, 1:k) / (1 - pm(0))
    for v in (0.1, 0.5, 0.9)
        u = F(1) + (F(2) - F(1)) * v
        @test GM._ds_z_zerotrunc(d, 2, v) ≈ quantile(Normal(), u) atol = 1e-10
    end
    # y = 1 spans [0, F(1)]
    @test GM._ds_z_zerotrunc(d, 1, 0.5) ≈ quantile(Normal(), F(1) * 0.5) atol = 1e-10

    # Under the true zero-truncated law the residuals are N(0, 1).
    rng = MersenneTwister(788)
    draw(d) = (while true; y = rand(rng, d); y >= 1 && return y; end)
    for d in (Poisson(0.4), Poisson(3.0), NegativeBinomial(2.0, 2.0 / (2.0 + 1.5)),
              NegativeBinomial(5.0, 5.0 / (5.0 + 0.3)))
        z = [GM._ds_z_zerotrunc(d, draw(d), rand(rng)) for _ in 1:20000]
        @test all(isfinite, z)
        @test abs(mean(z)) < 0.04
        @test abs(std(z) - 1) < 0.04
    end
end

# Audit follow-up on this PR. (1) The zero-truncated NB2 Dunn-Smyth residual was built from
# NegativeBinomial(r, r/(r+mu)); once mu/r < 1e-16 that success probability is exactly 1, so
# 1 - P(0) was 0 and every residual of the trait was NaN. (2) The zero-truncated Poisson mean and
# variance were formed by subtraction and were wrong at a tiny mu (mean below 1).
@testset "zero-truncated residuals and mean stay defined at a large r or a tiny mu" begin
    setprecision(BigFloat, 256) do
        # truncated NB2 CDF ends from a BigFloat pmf recursion
        function ref_ends(μ, r, k)
            μb, rb = big(μ), big(r)
            q = μb / (rb + μb)
            p0 = exp(-rb * log1p(μb / rb))
            t = p0; F = big(0.0)
            for j in 0:(k - 1)
                t *= q * (j + rb) / (j + 1); F += t
            end
            C = big(0.0)
            for j in k:(k + 3000)
                t *= q * (j + rb) / (j + 1); C += t
            end
            return F / (1 - p0), C / (1 - p0)
        end
        # v = 1 puts u at F(y); compare with the reference on whichever tail is smaller
        for (μ, r) in ((5.0, 1e17), (5.0, 1e10), (1e-3, 1e14), (exp(-30.0), 1e4), (1e-10, 1e8),
                       (3.0, 0.7), (0.4, 25.0), (200.0, 3.0)), y in (1, 2, 7)
            z = GM._ds_z_zt_nb2(μ, r, y, 1.0)
            @test isfinite(z)
            F, C = ref_ends(μ, r, y)
            if F <= 0.5
                @test cdf(Normal(), z) ≈ Float64(F) rtol = 1e-9
            else
                @test ccdf(Normal(), z) ≈ Float64(C) rtol = 1e-9
            end
        end
    end
    # a large r is the Poisson limit: the NB2 residual meets the zero-truncated Poisson one
    for y in (1, 3, 9), v in (0.2, 0.7)
        @test GM._ds_z_zt_nb2(5.0, 1e17, y, v) ≈ GM._ds_z_zerotrunc(Poisson(5.0), y, v) atol = 1e-9
    end

    # end to end: hand-built fits whose first trait sits below the eta clamp (mu = exp(-30))
    p, n = 3, 6
    Y = ones(Int, p, n); Y[1, 1] = 2
    β = [-40.0, 0.0, 0.5]; Λ = zeros(p, 1)
    fnb = GM.TruncatedNegBin2Fit(β, Λ, 1e6, GM.LogLink(), -1.0, true, 1, zeros(1), 1.0, :observed)
    fpt = GM.TruncatedNegBin2PerTraitFit(β, Λ, [1e6, 2.0, 1e17], GM.LogLink(), -1.0, true, 1,
                                         zeros(1), :observed)
    fpo = GM.TruncatedPoissonFit(β, Λ, GM.LogLink(), -1.0, true, 1, zeros(1))
    for f in (fnb, fpt, fpo), ty in (:dunnsmyth, :pearson)
        @test all(isfinite, residuals(f, Y; type = ty, rng = MersenneTwister(3)))
    end
    # y = 2 where P(y >= 2) is about mu / 2 = 4.7e-14: a far upper-tail residual, not NaN
    for f in (fnb, fpt, fpo)
        @test 7.0 < residuals(f, Y; rng = MersenneTwister(3))[1, 1] < 8.0
    end

    # zero-truncated Poisson mean / variance: mean = 1 + mu/2 + O(mu^2) > 1, variance = mu/2 + O(mu^2)
    for μ in (exp(-30.0), 1e-10, 1e-6)
        m, v = GM._zt_pois_meanvar(μ)
        @test m > 1
        @test m - 1 ≈ μ / 2 rtol = 1e-3 atol = 3e-16
        @test v ≈ μ / 2 rtol = 1e-5
    end
    for μ in (0.005, 0.02, 0.7, 4.0, 60.0)      # both branches agree with the textbook form
        m, v = GM._zt_pois_meanvar(μ)
        m0 = μ / (1 - exp(-μ))
        @test m ≈ m0 rtol = 1e-12
        @test v ≈ m0 * (1 + μ - m0) rtol = 1e-8
    end
    M = predict(fpo, Y; type = :mean)
    @test all(>(1), M) && all(M .> predict(fpo, Y; type = :response))
    @test residuals(fpo, Y; type = :pearson)[1, 2] ≈ 0 atol = 1e-6      # y = 1 at a mean of 1
    @test residuals(fpo, Y; type = :pearson)[1, 1] > 1e6                # y = 2, sd about 2e-7

    # :response is exp(eta) with eta clamped to [-30, 30]; :link is not clamped
    @test predict(fpo, Y; type = :link)[1, 1] == -40.0
    @test predict(fpo, Y; type = :response)[1, 1] == exp(-30.0)
    @test predict(fpo, Y; type = :response)[3, 1] == exp(0.5)
end
