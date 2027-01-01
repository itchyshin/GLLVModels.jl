using GLLVModels, Test, SHA, TOML, LinearAlgebra, ForwardDiff

# The two-part families could report converged = true far from the maximum likelihood
# (#484). The per-site mode search `_twopart_mode` took full Fisher-scoring steps with no
# damping and stopped at `maxiter` without a signal, and `twopart_loglik_site` scored
# whatever latent score it held. The value was finite, so no failure sentinel fired.
# At the simulation truth of the ZIP seed-101 data, 9 of 80 sites ran out of iterations
# and the package objective read -10085.3 against -930.4 with converged mode searches.
# The search now halves any step that lowers the site log-posterior, falls back to a
# damped Newton search on the observed positive-part curvature when Fisher scoring does
# not converge, and returns -Inf for a site whose search still fails, so the fitters'
# failure sentinel fires.
# Data: the class-audit receipts; recipes in the fixture header.

const _TP484_FIXTURE = joinpath(@__DIR__, "fixtures", "twopart_mode_search_484.toml")

function _tp484_data(name)
    d = TOML.parsefile(_TP484_FIXTURE)
    ds = d["datasets"][name]
    Y = reshape(Int.(ds["Y_column_major"]), d["p"], d["n"])
    @test bytes2hex(sha256(reinterpret(UInt8, vec(Int64.(Y))))) == ds["data_sha256"]
    return Y, ds, d["K"]
end

# ---------------------------------------------------------------------------------------
# Independent ZIP site evaluator. Its own density, its own mode search (damped Newton on
# the full ForwardDiff Hessian of the site log-posterior) and its own expected information
# (the exact observed count curvature, -∂²logf/∂ηc², by ForwardDiff). It shares no code
# with the package kernel. The Laplace value it returns is the package's formula for ZIP,
# ℓ(ẑ) − ½ẑ'ẑ − ½logdet A, where A uses the observed count weight (#739; before it, ZIP
# had no observed-curvature override and A used the expected information).
# ---------------------------------------------------------------------------------------
_tp484_lgt(x) = 1 / (1 + exp(-x))
_tp484_clamp(x) = clamp(x, -30.0, 30.0)
function _tp484_zip_logf(y, ηz, ηc)
    π = _tp484_lgt(ηz); μ = exp(ηc)
    return y == 0 ? log(π + (1 - π) * exp(-μ)) : log1p(-π) + y * ηc - μ - sum(log, 2:y; init = 0.0)
end
_tp484_q(y, Λ, βz, βc, z) =
    sum(_tp484_zip_logf(y[t], _tp484_clamp(βz[t]), _tp484_clamp(βc[t] + dot(Λ[t, :], z)))
        for t in eachindex(y)) - 0.5 * dot(z, z)

function _tp484_indep_mode(y, Λ, βz, βc)
    f = z -> _tp484_q(y, Λ, βz, βc, z)
    z = zeros(size(Λ, 2))
    for _ in 1:500
        g = ForwardDiff.gradient(f, z)
        maximum(abs, g) < 1e-11 && break
        C = cholesky(Symmetric(-ForwardDiff.hessian(f, z)); check = false)
        d = issuccess(C) ? C \ g : g
        step = 1.0
        while f(z .+ step .* d) < f(z) && step > 1e-12
            step /= 2
        end
        maximum(abs, step .* d) < 1e-14 && break
        z = z .+ step .* d
    end
    return z
end

_tp484_zip_observed_weight(y, ηz, ηc) =
    -ForwardDiff.derivative(e -> ForwardDiff.derivative(f -> _tp484_zip_logf(y, ηz, f), e), ηc)

function _tp484_indep_site(y, Λ, βz, βc)
    z = _tp484_indep_mode(y, Λ, βz, βc)
    W = [_tp484_zip_observed_weight(y[t], _tp484_clamp(βz[t]), _tp484_clamp(βc[t] + dot(Λ[t, :], z)))
         for t in eachindex(y)]
    return _tp484_q(y, Λ, βz, βc, z) - 0.5 * logdet(Symmetric(Λ' * (W .* Λ) + I))
end

# ---------------------------------------------------------------------------------------
# The pre-#484 per-site kernel (undamped Fisher scoring, then the Laplace value), kept
# apart from also reporting whether its loop converged. Used only where it DID converge,
# to check that the fix leaves those values alone.
# ---------------------------------------------------------------------------------------
function _tp484_old_site(fam, y, Λc, βz, βc; maxiter = 100, tol = 1e-9)
    G = GLLVModels
    p, K = size(Λc)
    Λz = zeros(p, K)
    z = zeros(K)
    conv = false
    for _ in 1:maxiter
        ηz = G._clamp_eta.(βz .+ Λz * z)
        ηc = G._clamp_eta.(βc .+ Λc * z)
        P = [G._tp_pieces(fam, y[t], ηz[t], ηc[t]) for t in 1:p]
        A = Λz' * (getindex.(P, 3) .* Λz)
        A .+= Λc' * (getindex.(P, 4) .* Λc)
        for d in 1:K
            A[d, d] += 1.0
        end
        g = Λz' * getindex.(P, 1)
        g .= g .+ Λc' * getindex.(P, 2) .- z
        Δ = G._safe_solve(Symmetric(A), g)
        (Δ === nothing || !all(isfinite, Δ)) && break
        z = z .+ Δ
        maximum(abs, Δ) < tol && (conv = true; break)
    end
    ηz = G._clamp_eta.(βz .+ Λz * z)
    ηc = G._clamp_eta.(βc .+ Λc * z)
    P = [G._tp_pieces(fam, y[t], ηz[t], ηc[t]) for t in 1:p]
    Wo = [G._tp_observed_Wc_z(fam, y[t], ηz[t], ηc[t], P[t][4]) for t in 1:p]
    A = Λz' * (getindex.(P, 3) .* Λz)
    A .+= Λc' * (Wo .* Λc)
    for d in 1:K
        A[d, d] += 1.0
    end
    ℓ = 0.0
    for t in 1:p
        ℓ += P[t][5]
    end
    return ℓ - 0.5 * dot(z, z) - 0.5 * logdet(Symmetric(A)), conv
end

@testset "Two-part mode search: damped, and fails loudly (#484)" begin
    G = GLLVModels

    @testset "each two-part family's score is the derivative of its own log-density" begin
        # The damped search accepts a step only if it raises the site log-posterior, so the
        # score that sets the step must be the gradient of that log-posterior. Before #484,
        # HurdleNB's positive-part score lacked the NB2 factor r/(r + mu) (off by up to a
        # factor 2.5 here), so its search converged to a point that is not the mode.
        fams = ((G.ZIPoisson(), (0, 1, 3, 9)), (G.ZINB(2.0), (0, 1, 5, 20)), (G.ZIB(10), (0, 1, 4, 10)),
                (G.HurdlePoisson(), (0, 1, 2, 7)), (G.HurdleNB(3.0), (0, 1, 2, 7, 30)),
                (G.DeltaGamma(2.0), (0.0, 0.3, 1.7)), (G.DeltaLogNormal(0.7), (0.0, 0.4, 2.2)),
                (G.BetaHurdle(5.0), (0.0, 0.1, 0.6)))
        for (fam, ys) in fams
            worst = 0.0
            for y in ys, ηc in (-1.5, 0.3, 1.5), ηz in (-1.0, 0.5)
                d = ForwardDiff.derivative(e -> G._tp_pieces(fam, y, ηz, e)[5], ηc)
                worst = max(worst, abs(G._tp_pieces(fam, y, ηz, ηc)[2] - d) / max(1, abs(d)))
            end
            @test worst < 1e-10
        end
    end

    @testset "ZIP seed-101 truth: every site reaches its mode and its true Laplace value" begin
        # Before: 9 of 80 sites stopped at maxiter = 100; the objective read -10085.3 and the
        # worst site -4871 against -21.25.
        Y, ds, K = _tp484_data("zip_s101")
        p, n = size(Y)
        βz = Float64.(ds["truth_beta_z"]); βc = Float64.(ds["truth_beta_c"])
        Λc = reshape(Float64.(ds["truth_Lambda_c_column_major"]), p, K)
        Λz = zeros(p, K)
        worst_grad = 0.0
        worst_gap = 0.0
        total = 0.0
        total_indep = 0.0
        for s in 1:n
            y = Y[:, s]
            z = G._twopart_mode(G.ZIPoisson(), y, Λz, Λc, βz, βc)
            worst_grad = max(worst_grad,
                             maximum(abs, ForwardDiff.gradient(zz -> _tp484_q(y, Λc, βz, βc, zz), z)))
            v = G.twopart_loglik_site(G.ZIPoisson(), y, Λz, Λc, βz, βc)
            vi = _tp484_indep_site(y, Λc, βz, βc)
            worst_gap = max(worst_gap, abs(v - vi))
            total += v; total_indep += vi
        end
        @test worst_grad < 1e-6        # every site's search stopped at a stationary point
        @test worst_gap < 1e-6         # and scored the independent converged value
        @test abs(G.zip_marginal_loglik_laplace(Y, Λc, βz, βc) - total_indep) < 1e-5
    end

    @testset "a search that cannot converge returns -Inf, never a finite value" begin
        Y, ds, K = _tp484_data("zip_s101")
        p, n = size(Y)
        βz = Float64.(ds["truth_beta_z"]); βc = Float64.(ds["truth_beta_c"])
        Λc = reshape(Float64.(ds["truth_Lambda_c_column_major"]), p, K)
        Λz = zeros(p, K)
        # One iteration per stage cannot reach tol = 1e-9 from z = 0 at these sites.
        for s in (24, 51, 74)
            @test G.twopart_loglik_site(G.ZIPoisson(), Y[:, s], Λz, Λc, βz, βc; maxiter = 1) == -Inf
        end
        @test G.zip_marginal_loglik_laplace(Y, Λc, βz, βc; maxiter = 1) == -Inf
        # ... so the fitter's sentinel fires and the fit does not claim convergence.
        fit = G.fit_zip_gllvm(Y; K = K, newton_maxiter = 1)
        @test !fit.converged
        @test fit.loglik == -Inf
    end

    @testset "stress sites: the step halving and the Newton guard are both needed" begin
        # Step halving in the Fisher stage. At a heavily zero-inflated stress point built
        # from the ZIP seed-101 truth (loadings x3, count intercepts - 1, zero-inflation
        # logits + 2), undamped Fisher scoring leaves sites 23 and 78 where the Newton
        # fallback cannot recover.
        Y, ds, K = _tp484_data("zip_s101")
        p = size(Y, 1)
        βz = Float64.(ds["truth_beta_z"]) .+ 2.0; βc = Float64.(ds["truth_beta_c"]) .- 1.0
        Λc = 3.0 .* reshape(Float64.(ds["truth_Lambda_c_column_major"]), p, K)
        worst = maximum(abs(G.twopart_loglik_site(G.ZIPoisson(), Y[:, s], zeros(p, K), Λc, βz, βc) -
                            _tp484_indep_site(Y[:, s], Λc, βz, βc)) for s in (23, 78))
        @test worst < 1e-6
        # The Newton guard. Two zero counts at a high Poisson mean: the observed
        # curvature is negative (the zero-inflated mixture bends the wrong way), so the
        # Newton matrix is indefinite on the way to the mode (z = -1.13) and its negative
        # weights must be dropped for the step to climb.
        y2 = [0, 0]; Λ2 = fill(2.5, 2, 1); βz2 = fill(-0.5, 2); βc2 = fill(2.0, 2)
        v2 = G.twopart_loglik_site(G.ZIPoisson(), y2, zeros(2, 1), Λ2, βz2, βc2)
        @test abs(v2 - _tp484_indep_site(y2, Λ2, βz2, βc2)) < 1e-6
    end

    @testset "where the old loop converged, the site value is unchanged (to 1e-8)" begin
        # Parameter points: the ZIP seed-101 truth and warm start, and the clean ZINB and
        # ZIB datasets at their warm starts. At every site where the pre-#484 undamped loop
        # converged, the new kernel must return the same value.
        cases = Any[]
        Y, ds, K = _tp484_data("zip_s101")
        p = size(Y, 1)
        push!(cases, (G.ZIPoisson(), Y, Float64.(ds["truth_beta_z"]), Float64.(ds["truth_beta_c"]),
                      reshape(Float64.(ds["truth_Lambda_c_column_major"]), p, K)))
        push!(cases, (G.ZIPoisson(), Y, G._zi_warmstart(Y, K)...))
        Y3, _, _ = _tp484_data("zinb_s103")
        push!(cases, (G.ZINB(10.0), Y3, G._zi_warmstart(Y3, K)...))
        Y4, ds4, _ = _tp484_data("zib_s104")
        push!(cases, (G.ZIB(ds4["N"]), Y4, G._zib_warmstart(Y4, ds4["N"], K)...))
        n_compared = 0
        worst = 0.0
        for (fam, Yc, βz, βc, Λc) in cases
            Λz = zeros(size(Λc))
            for s in axes(Yc, 2)
                old, conv = _tp484_old_site(fam, Yc[:, s], Λc, βz, βc)
                conv || continue
                new = G.twopart_loglik_site(fam, Yc[:, s], Λz, Λc, βz, βc)
                worst = max(worst, abs(new - old))
                n_compared += 1
            end
        end
        @test n_compared >= 240        # measured: 256 of the 320 site evaluations
        @test worst < 1e-8
    end

    @testset "public ZIP fit reaches the better optimum (base-s1 data)" begin
        # Before: -935.296 with converged = true. A restart reaches -920.603, and raising
        # the inner maxiter to 2000 alone moved the fit to -921.41.
        Y, _, K = _tp484_data("zip_base1")
        # #1006: this optimum sits on the observed-Laplace guard; the warning names the remedy.
        fit = @test_logs (:warn, r"hessian = :fisher") match_mode = :any G.fit_zip_gllvm(Y; K = K)
        @test !fit.converged
        @test fit.loglik >= -920.7
    end

    @testset "fits that were already fine do not move (to 1e-6)" begin
        # Pre-#484 values from main @ d9bc77412 (Julia 1.10.12).
        # ZINB: the old fit reported -781.2303888021, but at that point 2 of 80 site
        # searches had stopped at maxiter, together 3.5e-6 above their converged values.
        # The same point re-scored with converged modes reads -781.2303923103 (the
        # class-audit probe's own damped search gives -781.2303923161). The fit must land
        # there.
        Y3, _, K = _tp484_data("zinb_s103")
        f3 = G.fit_zinb_gllvm(Y3; K = K, hessian = :fisher)   # the Fisher surface these values were measured on (#932)
        @test abs(f3.loglik - (-781.2303923103)) < 1e-6
        @test f3.converged
        # ZIB: every old site search at the fitted point but one converged (that one to
        # within 2e-8), so the old value itself is the reference.
        Y4, ds4, _ = _tp484_data("zib_s104")
        f4 = G.fit_zib_gllvm(Y4; K = K, N = ds4["N"])
        @test abs(f4.loglik - (-820.1151365707786)) < 1e-6
        @test f4.converged
    end

    @testset "Newton stage: a near-converged site does not walk away when Λz != 0 (#500)" begin
        # PR #500 review, SHOULD-FIX 1: the small-step bypass at the top of the accept
        # test in `_twopart_mode_stage` (`norm(Δ) <= 1e-3 * (1 + norm(z))`) took every
        # step of that size unconditionally, without checking whether it raised the site
        # log-posterior q(z). For zero-inflated families with Λz != 0 (occurrence loadings
        # present) the Newton stage's step matrix omits the η^z/η^c cross-curvature and
        # mixes a Fisher W^z with an observed W^c, so a "small" step by that norm test can
        # still be a descent step. Reproducer found by random search (recorded verbatim,
        # not the reviewer's own untracked script): a ZINB(2) site with occurrence and
        # count loadings, y = [0, 13, 0, 0, 0, 1]. Fisher scoring nearly converges
        # (|grad q| = 6.1e-7); the pre-#500 bypass then raises |grad q| to 1.4e-3 and
        # fails at maxiter = 100, though the true Hessian at the Fisher iterate is
        # negative-definite (eigenvalues -11.67, -2.44), i.e. a healthy mode.
        y500 = [0, 13, 0, 0, 0, 1]
        Λz500 = [-0.08411049838001773 -1.2980988495589005
                 2.2575996449911377 1.9114606922694863
                 -0.4383545906976807 0.34147738096407787
                 -1.343429707551161 0.3948510212415177
                 1.5837541874068504 2.334839366832539
                 1.9465952693840505 1.647696097038088]
        Λc500 = [-0.9594119548138331 1.652194889645204
                 1.6188634145274499 -0.023811974272768602
                 1.7078897517336884 1.498032015079005
                 0.93769961857294 0.4597311511262226
                 2.761485044760618 -2.937346684327989
                 -2.023583688938316 -0.7485773875914757]
        βz500 = [-1.9808674062121012, -0.5805482177256127, -0.1957007600068396,
                 -0.17979167750042335, 0.6197668169969093, -0.04932546244202318]
        βc500 = [2.0166340534625276, 2.0178540308130906, 2.3121356912840962,
                 1.4421664943730117, 0.1963323668296605, 0.07421497633337726]
        fam500 = G.ZINB(2.0)

        z_fisher, ok_fisher = G._twopart_mode_stage(fam500, y500, Λz500, Λc500, βz500, βc500,
                                                     :fisher; maxiter = 100, tol = 1e-9)
        @test !ok_fisher    # Fisher scoring alone does not reach tol at this site
        g_fisher = ForwardDiff.gradient(
            zz -> G._twopart_logpost(fam500, y500, Λz500, Λc500, βz500, βc500, false, false, zz),
            z_fisher)
        @test maximum(abs, g_fisher) < 1e-5    # ... but it is already near the mode

        # The Newton fallback must converge at the default maxiter, not return -Inf.
        val500 = G.twopart_loglik_site(fam500, y500, Λz500, Λc500, βz500, βc500)
        @test isfinite(val500)

        # And it must land at a genuine stationary point of q, not merely stop early.
        z_newton, ok_newton = G._twopart_mode_stage(fam500, y500, Λz500, Λc500, βz500, βc500,
                                                     :newton; z0 = z_fisher, maxiter = 100, tol = 1e-9)
        @test ok_newton
        g_newton = ForwardDiff.gradient(
            zz -> G._twopart_logpost(fam500, y500, Λz500, Λc500, βz500, βc500, false, false, zz),
            z_newton)
        # This site's gradient is already below sqrt(tol) at z_fisher, so the Newton
        # stage's relaxed-convergence exit (checked before any step is attempted, #500
        # R1) fires on iteration 1 and returns the Fisher iterate unchanged: ok_newton
        # is true because the gradient meets the RELAXED tolerance, not the documented
        # `tol` contract (#500 S1/S2). This bound is the relaxed one (sqrt(tol) ~
        # 3.2e-5), not the tight one a genuinely converged Newton stationary point would
        # meet (see the R1 testset below for a case that takes real Newton/halving steps).
        @test maximum(abs, g_newton) < sqrt(1e-9)
        H_newton = ForwardDiff.hessian(
            zz -> G._twopart_logpost(fam500, y500, Λz500, Λc500, βz500, βc500, false, false, zz),
            z_newton)
        @test all(eigvals(Symmetric(H_newton)) .< 0)    # a healthy (negative-definite) mode
    end

    @testset "Newton stage: a q-decreasing small step is halved, not declared a failure (#500 R1)" begin
        # PR #500 verify (pr-500-verify.md), BLOCKING R1: the small-step branch above
        # (`norm(Δ) <= 1e-3 * (1 + norm(z))`) tried the full small step once and, if it
        # lowered q(z), either kept the current iterate (max|g| < sqrt(tol), a relaxed
        # "converged") or declared outright failure -- with no attempt to halve the step
        # first, unlike every other step in this search. At a healthy, negative-definite
        # mode this can still fire: the full small step's floating-point noise can make
        # q1 < q0 even though the site truly is at the mode, and max|g| can sit just
        # above sqrt(tol) so the relaxed exit does not cover it either, so the un-halved
        # branch declared -Inf at a converged site.
        #
        # Reproducer found by random search (recorded verbatim, not a seed drawn at test
        # time -- CI runs Julia 1.10 and 1.13, which draw different data from the same
        # seed): a ZIP site, loadings at scale x2, occurrence loadings present
        # (Λz != 0), y = [84, 9, 0, 0, 0, 1958]. The Newton stage started at a 1e-4
        # perturbation of a mode independently verified by full-Hessian Newton refine
        # (|grad q| < 1e-10, negative-definite Hessian). On acb0563a9 the un-halved
        # small-step branch declares this perturbed start a failure; after R1 it takes
        # the halving loop and lands back at the mode.
        yR1 = [84.0, 9.0, 0.0, 0.0, 0.0, 1958.0]
        ΛzR1 = [0.037188611098819574 -2.152948798382778
                -2.292477733826876 -1.8519783638265486
                2.446614048125441 1.730830357665107
                -2.8247842474608995 2.9639940211349574
                3.9113355445386886 -2.2609809458173267
                -0.8067485107480427 5.5061965718506]
        ΛcR1 = [3.2372496876879966 4.001878863995055
                0.7170873486889502 0.5983496276784183
                3.0009117104005685 -2.96860058116712
                -1.1541529143410467 3.1623578159368564
                1.011252293792797 -0.30828558594789873
                3.152206490230297 -2.894587858639107]
        βzR1 = [-0.05216049472730456, -0.8719988038642438, 0.160483254815714,
                0.4901810450071207, 1.077262385190342, -0.7217178804884182]
        βcR1 = [0.3540542138106729, 0.8031394352696253, 0.8368604127121863,
                0.1695990663779502, 0.9087617797879823, 0.7356725658701869]
        famR1 = G.ZIPoisson()
        zR1_mode = [1.783340182625326, -0.4222764444885066]    # independent full-Hessian refine
        zR1_pert = [1.7832804356714147, -0.4223566336492351]   # 1e-4 perturbation of zR1_mode

        gR1_mode = ForwardDiff.gradient(
            zz -> G._twopart_logpost(famR1, yR1, ΛzR1, ΛcR1, βzR1, βcR1, false, false, zz),
            zR1_mode)
        @test maximum(abs, gR1_mode) < 1e-9    # zR1_mode is genuinely a stationary point
        HR1_mode = ForwardDiff.hessian(
            zz -> G._twopart_logpost(famR1, yR1, ΛzR1, ΛcR1, βzR1, βcR1, false, false, zz),
            zR1_mode)
        @test all(eigvals(Symmetric(HR1_mode)) .< 0)    # ... and negative-definite, i.e. healthy

        z_r1, ok_r1 = G._twopart_mode_stage(famR1, yR1, ΛzR1, ΛcR1, βzR1, βcR1, :newton;
                                            z0 = zR1_pert, maxiter = 100, tol = 1e-9)
        @test ok_r1                     # must not be false -Inf (the R1 bug on acb0563a9)
        g_r1 = ForwardDiff.gradient(
            zz -> G._twopart_logpost(famR1, yR1, ΛzR1, ΛcR1, βzR1, βcR1, false, false, zz),
            z_r1)
        @test maximum(abs, g_r1) < 1e-6                          # a real stationary point
        @test maximum(abs, z_r1 .- zR1_mode) < 1e-6               # ... and it is the SAME mode
        val_r1 = G.twopart_loglik_site(famR1, yR1, ΛzR1, ΛcR1, βzR1, βcR1)
        @test isfinite(val_r1)          # the natural (z0 = 0) path must also reach this mode
    end

    @testset "Newton stage: a step below the rounding error of q is taken at the relaxed exit" begin
        # Near the mode the Newton step is ~1e-8 and changes the site log-posterior q by
        # one or two ulps, so `q1 >= q0` is decided by rounding. When it came out false,
        # the relaxed exit (max|g| < sqrt(tol)) kept the PREVIOUS iterate, 4e-9 to 4e-8
        # from the mode, and which way the rounding fell changed with every parameter
        # perturbation. The log-det term is first order in that error, so the Laplace
        # objective became jagged at ~1e-9 and the central-difference Hessian behind
        # confint was off (beta[2] SE 0.081034 vs gllvmTMB 0.081104 on the
        # fam_delta_gamma_seed2 parity scorecard fixture).
        #
        # Site 114 of that fixture at the Julia fit (predictor = :shared, so Λz = Λc != 0;
        # disp_group = :species). Fisher scoring does not converge here (expected weight
        # α far below the observed α y / μ at y = 16.3), so the Newton stage finishes.
        α114 = [1.7827062695053701, 2.808410459332804, 2.5947947207761812,
                2.8732545805626883, 3.058619453582046]
        β114 = [-0.2981025162368324, -0.04898398372551023, 0.12688362953248075,
                0.24996373510616246, 0.4651316204468453]
        Λ114 = reshape([-0.6520514909158612, -0.6163755872127598, -0.42858774689865653,
                        -0.3349498115236757, -0.19050864105311427], 5, 1)
        y114 = [0.0, 16.308223423843, 0.0, 0.0, 0.0]
        fam114 = G.DeltaGamma.(α114)
        q114(zz) = G._twopart_logpost(fam114, y114, Λ114, Λ114, β114, β114, false, false, zz)

        z114, ok114 = G._twopart_mode_search(fam114, y114, Λ114, Λ114, β114, β114;
                                             maxiter = 100, tol = 1e-9)
        @test ok114
        @test maximum(abs, ForwardDiff.gradient(q114, z114)) < 1e-10   # main: 1.7e-8

        # The site Laplace value is smooth in beta: the residual of a quartic fit over
        # +-1.2e-4 is rounding-level (main: 1.6e-9, jumps between neighbouring points).
        ts = collect(range(-1.2e-4, 1.2e-4; length = 13))
        vals = map(ts) do t
            b = copy(β114); b[1] += t
            G.twopart_loglik_site(fam114, y114, Λ114, Λ114, b, b)
        end
        Aq = hcat(ones(13), ts, ts .^ 2, ts .^ 3, ts .^ 4)
        @test maximum(abs, vals .- Aq * (Aq \ vals)) < 1e-11
    end

    @testset "Newton stage: the same rounding-level step is taken for a ZINB site with occurrence loadings" begin
        # The relaxed exit is shared by every family with Λz != 0, not only DeltaGamma.
        # Site found by a StableRNG(1208) random search (ZINB(2), p = 5, K = 1, shared
        # Λz = Λc and βz = βc, y without zeros): main leaves |grad q| = 1.8e-8 at the
        # returned mode, the rounding-aware exit gives ~1e-15.
        Λzi = reshape([-0.04038550760059203, -0.4302202835945574, -0.8133683502781468,
                       0.4968957351672514, 0.2212239101070983], 5, 1)
        βzi = [0.3218230257961112, -0.8420861477307903, 0.16921099880746548,
               -0.38971852163790693, 0.3569730995838122]
        yzi = [9.0, 13.0, 8.0, 7.0, 8.0]
        famzi = fill(G.ZINB(2.0), 5)
        zzi, okzi = G._twopart_mode_search(famzi, yzi, Λzi, Λzi, βzi, βzi;
                                           maxiter = 100, tol = 1e-9)
        @test okzi
        @test maximum(abs, ForwardDiff.gradient(
            zz -> G._twopart_logpost(famzi, yzi, Λzi, Λzi, βzi, βzi, false, false, zz), zzi)) < 1e-10
    end

    @testset "Newton stage: the rounding allowance holds for a DeltaGamma site whose log-density terms cancel" begin
        # The allowance scales with |q0|, but the Gamma log-density sums terms (lgamma,
        # alpha*log, (alpha-1)*log y) far larger than q, so at alpha = 100 the rounding
        # noise in q (~3e-14) exceeds it (5e-15) and a valid Newton step 3e-8 from the mode
        # was refused (|grad q| stayed 1.1e-7). A step that shrinks max|g| is also taken.
        Λg = reshape([-0.11, 0.112, -0.026, -0.037, 0.298], 5, 1)
        βg = [-0.831, -0.189, -0.113, -0.308, -0.146]
        yg = [0.502, 0.787, 0.881, 0.787, 0.0]
        famg = G.DeltaGamma.(fill(100.0, 5))
        zg, okg = G._twopart_mode_stage(famg, yg, Λg, Λg, βg, βg, :newton;
                                        z0 = [-0.691768817649855], maxiter = 100, tol = 1e-9)
        @test okg
        @test maximum(abs, ForwardDiff.gradient(
            zz -> G._twopart_logpost(famg, yg, Λg, Λg, βg, βg, false, false, zz), zg)) < 1e-10
    end
end
