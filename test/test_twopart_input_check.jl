# Two-part fitters reject an observed value outside the family's support (2026-09-28).
#
# WHY THIS FILE EXISTS: every two-part log-density branches on `if y > 0`, so an
# observed NaN or negative value took the zero branch and was scored as an observed
# zero; the fit then reported `converged = true`. Beta-hurdle additionally clamped
# values >= 1 into (0,1). NaN is not a missing-value marker in this package (only
# `missing` is, via `observed_mask`), so such a value is invalid input and must be
# refused up front with an ArgumentError naming the value, its index and the support.
#
# What is deliberately NOT rejected here (bootstrap draws in the #504 verdict
# slices rely on these failing softly, as a non-converged fit, not as a throw):
# a half count 0.5 (count families), 1e300 (all), and N + 1 for ZIB. Those already
# end on the fitter's failure verdict, so they are not silently mis-scored.

using GLLVModels, Test, Random

const GM = GLLVModels

function _tp_argerr_msg(f)
    try
        f()
    catch e
        return e isa ArgumentError ? e.msg : "not an ArgumentError: $(typeof(e))"
    end
    return "no throw"
end

@testset "two-part fitters reject observed out-of-support values" begin
    Random.seed!(11)
    p, n, K = 4, 30, 1
    Z = randn(K, n); L = 0.5 .* randn(p, K); H = 0.3 .* randn(p) .+ L * Z
    occ = rand(p, n) .< 0.7
    Ycount = Float64[occ[t, s] ? rand(1:6) : 0 for t in 1:p, s in 1:n]
    Ypos = [occ[t, s] ? exp(0.2 * randn() + H[t, s]) : 0.0 for t in 1:p, s in 1:n]
    Yprop = [occ[t, s] ? clamp(0.3 + 0.1 * randn(), 0.05, 0.95) : 0.0 for t in 1:p, s in 1:n]
    N = 8
    Ybin = Float64[occ[t, s] ? rand(0:N) : 0 for t in 1:p, s in 1:n]
    X = 0.2 .* randn(p, n, 2)

    # (label, fitter, valid Y, invalid observed values)
    counts_bad = (NaN, -1.0)
    positive_bad = (NaN, -1.0, Inf)
    entries = [
        ("fit_zip_gllvm", Y -> GM.fit_zip_gllvm(Y; K), Ycount, counts_bad),
        ("fit_zip_gllvm_cov", Y -> GM.fit_zip_gllvm_cov(Y; X, K), Ycount, counts_bad),
        ("fit_zinb_gllvm", Y -> GM.fit_zinb_gllvm(Y; K), Ycount, counts_bad),
        ("fit_zinb_gllvm_cov", Y -> GM.fit_zinb_gllvm_cov(Y; X, K), Ycount, counts_bad),
        ("fit_hurdle_poisson_gllvm", Y -> GM.fit_hurdle_poisson_gllvm(Y; K), Ycount, counts_bad),
        ("fit_hurdle_nb_gllvm", Y -> GM.fit_hurdle_nb_gllvm(Y; K), Ycount, counts_bad),
        ("fit_zib_gllvm", Y -> GM.fit_zib_gllvm(Y; K, N), Ybin, counts_bad),
        ("fit_zib_gllvm_cov", Y -> GM.fit_zib_gllvm_cov(Y; X, K, N), Ybin, counts_bad),
        ("fit_delta_lognormal_gllvm", Y -> GM.fit_delta_lognormal_gllvm(Y; K), Ypos, positive_bad),
        ("fit_delta_gamma_gllvm", Y -> GM.fit_delta_gamma_gllvm(Y; K), Ypos, positive_bad),
        ("fit_delta_gamma_gllvm_va", Y -> GM.fit_delta_gamma_gllvm_va(Y; K), Ypos, positive_bad),
        ("fit_beta_hurdle_gllvm", Y -> GM.fit_beta_hurdle_gllvm(Y; K), Yprop,
         (NaN, -0.2, -Inf, 1.0, 1.5)),
    ]

    @testset "$label rejects $v" for (label, fit, Y, bad) in entries, v in bad
        B = copy(Y)
        B[2, 3] = v
        msg = _tp_argerr_msg(() -> fit(B))
        @test occursin(label, msg)
        @test occursin(string(v), msg)
        @test occursin("[2, 3]", msg)
    end

    @testset "$label: valid data still fits" for (label, fit, Y, bad) in entries
        f = fit(Y)
        @test f.converged == true
        @test isfinite(f.loglik)
    end

    # The dispatcher routes through the same fitters, so the check reaches it too.
    @testset "fit_gllvm dispatcher propagates the check" begin
        B = copy(Ycount); B[1, 1] = NaN
        @test_throws ArgumentError GM.fit_gllvm(B; family = ZIPoisson(), K)
        B = copy(Yprop); B[1, 1] = 1.0
        @test_throws ArgumentError GM.fit_gllvm(B; family = BetaHurdle(), K)
    end

    # Soft-failure draws used by the #504 bootstrap-verdict tests stay soft:
    # no ArgumentError, the fitter returns its failure verdict instead.
    @testset "soft-failure draws are not newly rejected" begin
        B = copy(Ycount); B[1, 1] = 0.5
        f = GM.fit_zip_gllvm(B; K)
        @test !f.converged
        B = copy(Ybin); B[1, 1] = N + 1
        f = GM.fit_zib_gllvm(B; K, N)
        @test !f.converged
        B = copy(Ypos); B[1, 1] = 1e300
        f = GM.fit_delta_lognormal_gllvm(B; K)
        @test !f.converged
    end
end

# #1548: the post-fit methods that take a data matrix refuse the same out-of-support
# values as the fitter (DeltaLogNormal, HurdlePoisson, DeltaGamma, HurdleNB, ZIP, ZINB), and valid data is untouched.
@testset "post-fit predict/fitted/residuals refuse out-of-support Y (#1548)" begin
    Random.seed!(11270402)
    p, n, K = 3, 24, 1
    Yd = [rand() < 0.2 ? 0.0 : exp(0.3 * randn()) for t in 1:p, s in 1:n]
    Yh = Float64.(rand(0:4, p, 28))
    entries = [
        ("delta-lognormal", Y -> GM.fit_delta_lognormal_gllvm(Y; K), Yd, -0.25),
        ("hurdle-Poisson", Y -> GM.fit_hurdle_poisson_gllvm(Y; K), Yh, -1.0),
        ("delta-gamma", Y -> GM.fit_delta_gamma_gllvm(Y; K), Yd, -0.25),
        ("hurdle-NB", Y -> GM.fit_hurdle_nb_gllvm(Y; K), Yh, -1.0),
        ("ZIP", Y -> GM.fit_zip_gllvm(Y; K), Yh, -1.0),
        ("ZINB", Y -> GM.fit_zinb_gllvm(Y; K), Yh, -1.0),
    ]
    @testset "$label" for (label, fitter, Y, v) in entries
        fit = fitter(Y)
        B = copy(Y); B[2, 3] = v
        @test_throws ArgumentError fitter(B)
        for (name, f) in (("predict", predict), ("fitted", fitted), ("residuals", residuals))
            msg = _tp_argerr_msg(() -> f(fit, B))
            @test occursin("[2, 3]", msg)
            @test occursin(string(v), msg)
            @test occursin("outside the family's support", msg)
        end
        # NaN is not a missing-value marker here either
        B[2, 3] = NaN
        @test_throws ArgumentError predict(fit, B)
        @test_throws ArgumentError residuals(fit, B)
        # valid data: unchanged (finite output, same shape)
        @test size(predict(fit, Y)) == size(Y)
        @test all(isfinite, fitted(fit, Y))
        @test all(isfinite, residuals(fit, Y; rng = MersenneTwister(1)))
    end
end
