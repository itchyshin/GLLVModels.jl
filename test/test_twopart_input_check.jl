# Two-part fitters reject an observed value outside the family's support (2026-09-28).
#
# WHY THIS FILE EXISTS: every two-part log-density branches on `if y > 0`, so an
# observed NaN or negative value took the zero branch and was scored as an observed
# zero; the fit then reported `converged = true`. Beta-hurdle additionally clamped
# values >= 1 into (0,1). NaN is not a missing-value marker in this package (only
# `missing` is, via `observed_mask`), so such a value is invalid input and must be
# refused up front with an ArgumentError naming the value, its index and the support.
#
# The count fitters also refuse a value that is not a whole number (0.5, Inf; refs #1521).
# What is deliberately NOT rejected here (bootstrap draws in the #504 verdict
# slices rely on these failing softly, as a non-converged fit, not as a throw):
# 1e300 (all, a whole number) and N + 1 for ZIB. Those already end on the fitter's
# failure verdict, so they are not silently mis-scored.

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
        # `Ycount` shows no overdispersion, so the three NB2 fits end with a size `r` that the
        # data cannot estimate and say so (refs #2046); every other fit converges.
        flat_size = label in ("fit_hurdle_nb_gllvm", "fit_zinb_gllvm", "fit_zinb_gllvm_cov")
        @test f.converged == !flat_size
        @test isfinite(f.loglik)
    end

    # The dispatcher routes through the same fitters, so the check reaches it too.
    @testset "fit_gllvm dispatcher propagates the check" begin
        B = copy(Ycount); B[1, 1] = NaN
        @test_throws ArgumentError GM.fit_gllvm(B; family = ZIPoisson(), K)
        B = copy(Yprop); B[1, 1] = 1.0
        @test_throws ArgumentError GM.fit_gllvm(B; family = BetaHurdle(), K)
    end

    # Counts that are not whole numbers are refused by every count fitter (refs #1512, #1521).
    @testset "$label refuses a count of $v" for (label, fit, Y, bad) in entries[1:8],
                                                v in (0.5, 2.25, Inf)
        B = copy(Y)
        B[2, 3] = v
        msg = _tp_argerr_msg(() -> fit(B))
        @test occursin(label, msg)
        @test occursin("[2, 3] = $v", msg)
        @test occursin("counts must be whole numbers", msg)
        @test !occursin("mask", msg) && !occursin("missing", msg)
    end

    @testset "fit_gllvm refuses non-integer counts: $(nameof(typeof(fam)))" for fam in
            (GM.HurdlePoisson(), GM.HurdleNB(), ZIPoisson(), GM.ZINegBin())
        B = copy(Ycount); B[1, 1] = 1.5
        @test occursin("counts must be whole numbers",
                       _tp_argerr_msg(() -> GM.fit_gllvm(B; family = fam, K)))
    end

    # Soft-failure draws used by the #504 bootstrap-verdict tests stay soft:
    # no ArgumentError, the fitter returns its failure verdict instead.
    @testset "soft-failure draws are not newly rejected" begin
        B = copy(Ycount); B[1, 1] = 1e300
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

# A response whose row count differs from the loadings' was read out of bounds
# (2026-12-14). The site kernels index `y[t]` for t in 1:size(Λc, 1) under `@inbounds`,
# so `Y` one row short returned a finite log-likelihood built from the next column's
# first entry, and `Y` one row long read past the linear predictor (a garbage value,
# or `-Inf`). Both are now a DimensionMismatch, for every two-part marginal and for
# the per-site kernel.
@testset "two-part marginals refuse a Y whose rows do not match the loadings" begin
    Random.seed!(12)
    p, n, K = 4, 12, 1
    Λ = 0.3 .* randn(p, K); bz = zeros(p); bc = fill(0.2, p)
    Yc = Float64.(rand(0:3, p + 1, n))                       # counts, p + 1 rows
    Yp = [rand() < 0.7 ? exp(0.2 * randn()) : 0.0 for _ in 1:(p + 1), _ in 1:n]
    Yu = [rand() < 0.7 ? clamp(0.4 + 0.1 * randn(), 0.05, 0.95) : 0.0 for _ in 1:(p + 1), _ in 1:n]
    marginals = [
        ("hurdle_poisson", Y -> GM.hurdle_poisson_marginal_loglik_laplace(Y, Λ, bz, bc), Yc),
        ("hurdle_nb", Y -> GM.hurdle_nb_marginal_loglik_laplace(Y, Λ, bz, bc, 3.0), Yc),
        ("zip", Y -> GM.zip_marginal_loglik_laplace(Y, Λ, bz, bc), Yc),
        ("zinb", Y -> GM.zinb_marginal_loglik_laplace(Y, Λ, bz, bc, 3.0), Yc),
        ("zib", Y -> GM.zib_marginal_loglik_laplace(Y, Λ, bz, bc, 3), Yc),
        ("delta_lognormal", Y -> GM.delta_lognormal_marginal_loglik_laplace(Y, Λ, bz, bc, 0.5), Yp),
        ("delta_lognormal per-trait", Y -> GM.delta_lognormal_marginal_loglik_laplace(Y, Λ, bz, bc, fill(0.5, p)), Yp),
        ("delta_gamma", Y -> GM.delta_gamma_marginal_loglik_laplace(Y, Λ, bz, bc, 2.0), Yp),
        ("delta_gamma per-trait", Y -> GM.delta_gamma_marginal_loglik_laplace(Y, Λ, bz, bc, fill(2.0, p)), Yp),
        ("beta_hurdle", Y -> GM.beta_hurdle_marginal_loglik_laplace(Y, Λ, bz, bc, 6.0), Yu),
    ]
    @testset "$label" for (label, ll, Y) in marginals
        @test isfinite(ll(Y[1:p, :]))                         # matching rows: unchanged
        @test_throws DimensionMismatch ll(Y[1:(p - 1), :])    # one row short
        @test_throws DimensionMismatch ll(Y)                  # one row long
    end
    # The per-site kernel and the mode search used by getLV.
    y = Yc[:, 1]; Λz = zeros(p, K)
    @test_throws DimensionMismatch GM.twopart_loglik_site(GM.HurdlePoisson(), y[1:(p - 1)], Λz, Λ, bz, bc)
    @test_throws DimensionMismatch GM.twopart_loglik_site(GM.HurdlePoisson(), y, Λz, Λ, bz, bc)
    @test_throws DimensionMismatch GM._twopart_mode(GM.HurdlePoisson(), y, Λz, Λ, bz, bc)
    # A per-species family vector of the wrong length is refused too.
    @test_throws DimensionMismatch GM.twopart_marginal_loglik_laplace(
        GM.DeltaGamma.(fill(2.0, p - 1)), Yp[1:p, :], Λz, Λ, bz, bc)
    # An empty Y (no sites) with the wrong row count is still refused.
    @test_throws DimensionMismatch GM.hurdle_poisson_marginal_loglik_laplace(zeros(p + 1, 0), Λ, bz, bc)
    @test GM.hurdle_poisson_marginal_loglik_laplace(zeros(p, 0), Λ, bz, bc) == 0.0
end
