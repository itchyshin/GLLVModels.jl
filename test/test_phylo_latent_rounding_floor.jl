# #822: fit_phylo_latent_gllvm may tag a stop at the objective's rounding floor, under a
# documented criterion (src/phylo_latent.jl, `_phylo_latent_floor_check`): PD finite-difference Hessian,
# Newton decrement g' H^-1 g / 2 <= 1000 * eps() * max(1, |nll|), and max |g| <= 100 * max(g_tol, 1e-5).
# `converged = true` is set only when the stored `gradient_norm` is already `<= g_tol`.
#
# Forcing design (platform-independent): `g_tol = 1e-9` is below what the central-difference gradient
# can resolve, so the fit stops at the floor with `gradient_norm > g_tol` and must not report
# `converged = true`. A fit that is NOT at a stationary point (iteration-limited, or parameters
# displaced from the optimum) must not be tagged `:rounding_floor`.
# The issue's own repro (DEP, d = 4, 120 tips) is the default-start fit of
# test/fixtures/cov_phylo_twins_p1.toml.
using Test, LinearAlgebra, Random, StableRNGs, TOML, GLLVModels

const _PLRF_NEWICK = "(((s1:2,s2:2):1,(s3:1,s4:1):2):1,((s5:1.5,s6:1.5):1,(s7:1,s8:1):1.5):1.5);"

function _plrf_data(; seed = 822, n_traits = 3, reps = 4)
    rng = StableRNG(seed)
    tips = ["s$(i)" for i in 1:8]
    phy = GLLVModels.augmented_phy(_PLRF_NEWICK; correlation = true)
    C = GLLVModels.sigma_phy_dense(phy)
    o = sortperm(phy.leaf_names)
    C = C[o, o]
    L = cholesky(Symmetric(C + 1e-12I)).L
    loading = [0.8 0.0; 0.4 0.5; -0.3 0.6][1:n_traits, :]
    g = reduce(hcat, [L * randn(rng, 8) for _ in 1:2])
    obs = repeat(1:8; inner = reps)
    Y = collect(range(-0.5, 0.5; length = n_traits)) .+ loading * g[obs, :]' .+
        0.3 .* randn(rng, n_traits, length(obs))
    return Y, tips[obs]
end

function _plrf_stationarity(fit)
    f = theta -> GLLVModels._precision_multivariate_nll(fit.response, fit.phy, theta;
        rank = fit.rank, mode = fit.mode, residual_mode = fit.residual_mode,
        species_id = fit.species_id, mean_design = fit.mean_design)
    g = similar(fit.parameters)
    GLLVModels._pmv_fd_gradient!(g, f, fit.parameters)
    H = Symmetric(GLLVModels._fd_hessian(f, fit.parameters))
    return (pd = isposdef(H), decrement = dot(g, H \ g) / 2, gmax = maximum(abs, g),
        value = f(fit.parameters))
end

@testset "phylo_latent rounding-floor convergence (#822)" begin
    Y, sp = _plrf_data()
    default = fit_phylo_latent_gllvm(Y, sp; d = 2, tree = _PLRF_NEWICK)
    @test default.converged && default.stopping_reason === :converged   # default g_tol: unchanged path

    @testset "g_tol below FD resolution: never converged when gradient_norm > g_tol" begin
        fit = fit_phylo_latent_gllvm(Y, sp; d = 2, tree = _PLRF_NEWICK, g_tol = 1e-9)
        @test !(fit.converged && fit.gradient_norm > 1e-9)
        @test fit.stopping_reason !== :rounding_floor || fit.gradient_norm <= 1e-9
        st = _plrf_stationarity(fit)                         # independent of the fitter's own gate
        @test st.pd && fit.hessian_positive_definite
        @test st.decrement <= 1000 * eps() * max(1.0, abs(st.value))
        @test st.gmax <= 100 * 1e-5
        @test abs(fit.loglik - default.loglik) <= 1e-6       # same optimum as the default-tolerance fit
    end

    @testset "not accepted away from a stationary point" begin
        few = fit_phylo_latent_gllvm(Y, sp; d = 2, tree = _PLRF_NEWICK, g_tol = 1e-9, iterations = 2)
        @test !few.converged && few.stopping_reason === :iteration_limit
        @test few.stopping_reason !== :rounding_floor
        # Public route from a displaced start: the floor rule must not accept it.
        displaced = fit_phylo_latent_gllvm(Y, sp; d = 2, tree = _PLRF_NEWICK,
            start = default.parameters .+ 0.3, iterations = 1, g_tol = 1e-9)
        @test !displaced.converged
        @test displaced.stopping_reason !== :rounding_floor
        # Displaced parameters: the criterion itself must refuse (gradient / decrement far from the floor).
        moved = GLLVModels.fit_precision_multivariate(Y, default.phy; rank = 2, mode = :barelowrank,
            residual_mode = :shared, species_id = default.species_id, start = default.parameters .+ 0.3,
            iterations = 1, g_tol = 1e-9)
        @test !moved.converged
        accepted, decrement, gmax = GLLVModels._phylo_latent_floor_check(moved, 1e-9)
        @test !accepted
        @test decrement > 1000 * eps() * max(1.0, abs(moved.loglik)) || gmax > 100 * 1e-5
    end
end

# Issue #822's own cell: COV-PHYLO-DEP, d = 4, 120 tips, default g_tol = 1e-5.
# Stationarity is asserted regardless of the flag. `converged = true` is allowed
# only when gradient_norm <= g_tol; if this default-start fit is not converged,
# the PR cannot close the issue.
@testset "issue #822 repro: DEP d = 4, 120 tips" begin
    toml = joinpath(@__DIR__, "fixtures", "cov_phylo_twins_p1.toml")
    @test isfile(toml)
    fx = TOML.parsefile(toml)
    T = Int(fx["n_traits"])
    tips = String.(fx["tip_labels"])
    sp = String.(fx["observation_species"])
    Y = permutedims(reshape(Float64.(fx["Y"]), length(sp), T))
    @test T == 4 && length(tips) == 120
    fit = fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = T, tree = fx["newick"])
    @test fit.rank == T
    @test !(fit.converged && fit.gradient_norm > 1e-5)
    # #989: this fit reaches the same optimum on every runner, but depending on the BLAS the
    # finite-difference gradient norm can land just above the default g_tol = 1e-5 (observed
    # about 1.76e-5 on Julia 1.10 / ubuntu). The fitter then correctly leaves `converged = false`
    # (`:gradient_not_converged`); `converged = true` stays tied to g_tol (see the check above).
    # Accept either a converged fit, or that stall only when the gradient norm is within
    # 5 * g_tol. A fit actually away from the optimum still fails the stationarity, Hessian and
    # log-likelihood checks below.
    @test fit.converged ? fit.stopping_reason ∈ (:converged, :rounding_floor) :
          (fit.stopping_reason === :gradient_not_converged && fit.gradient_norm <= 5 * 1e-5)
    st = _plrf_stationarity(fit)
    @test st.pd && fit.hessian_positive_definite
    @test st.decrement <= 1e-9
    @test st.gmax <= 1e-4
    @test abs(fit.loglik - Float64(fx["dep"]["loglik"])) <= 1e-6
end

# The dense route factorises `Symmetric(vcv)`, which reads the upper triangle
# only: a non-symmetric vcv was fitted as if its lower triangle did not exist
# (R's `solve()` reads the whole matrix), and a NaN or Inf reached LAPACK.
@testset "phylo_latent refuses a non-symmetric or non-finite vcv / Ainv" begin
    labels = ["A", "B", "C", "D", "E", "F"]
    # Balanced-pair tip correlation: unit diagonal, 0.5 within (A,B), (C,D), (E,F).
    V = Matrix{Float64}(I, 6, 6)
    for (i, j) in ((1, 2), (3, 4), (5, 6))
        V[i, j] = V[j, i] = 0.5
    end
    species = repeat(labels, 4)
    Y = [sin(1.7 * t + 0.9 * o) + 0.3 * cos(0.4 * t * o) for t in 1:3, o in 1:24]
    fit = fit_phylo_latent_gllvm(Y, species; d = 1, vcv = V, tip_labels = labels)
    @test isfinite(fit.loglik)
    # A precision that is symmetric only to rounding (an inverse) is admitted.
    fit_inv = fit_phylo_latent_gllvm(Y, species; d = 1, Ainv = inv(V), tip_labels = labels)
    @test isapprox(fit_inv.loglik, fit.loglik; atol = 1e-6)
    lower = copy(V); lower[2, 1] = 0.9
    upper = copy(V); upper[1, 2] = 0.9
    for bad in (lower, upper)
        @test_throws r"phylo_vcv must be symmetric.*GJL-GATE-PHYLO-LATENT-VCV" fit_phylo_latent_gllvm(
            Y, species; d = 1, vcv = bad, tip_labels = labels)
        @test_throws r"phylo_vcv must be symmetric" fit_phylo_latent_gllvm(
            Y, species; d = 1, A = bad, tip_labels = labels)
        @test_throws r"Ainv must be symmetric" fit_phylo_latent_gllvm(
            Y, species; d = 1, Ainv = bad, tip_labels = labels)
    end
    for v in (NaN, Inf)
        bad = copy(V); bad[3, 3] = v
        @test_throws r"phylo_vcv must contain only finite values" fit_phylo_latent_gllvm(
            Y, species; d = 1, vcv = bad, tip_labels = labels)
        @test_throws r"Ainv must contain only finite values" fit_phylo_latent_gllvm(
            Y, species; d = 1, Ainv = bad, tip_labels = labels)
    end
    # A tip that no species uses is not read: a NaN or a one-sided entry there
    # leaves the fit unchanged. The same entries in Ainv enter its inverse.
    V7 = Matrix{Float64}(I, 7, 7); V7[1:6, 1:6] = V
    labels7 = [labels; "X"]
    nan7 = copy(V7); nan7[7, 7] = NaN
    one7 = copy(V7); one7[7, 1] = 0.3
    for M in (V7, nan7, one7)
        @test fit_phylo_latent_gllvm(Y, species; d = 1, vcv = M, tip_labels = labels7).loglik == fit.loglik
    end
    @test_throws r"Ainv must contain only finite values" fit_phylo_latent_gllvm(
        Y, species; d = 1, Ainv = nan7, tip_labels = labels7)
    @test_throws r"Ainv must be symmetric" fit_phylo_latent_gllvm(
        Y, species; d = 1, Ainv = one7, tip_labels = labels7)
    # Rounding in a stored matrix (1e-6 relative) is admitted; 1e-4 is not. The
    # entries named are those of the matrix passed in.
    round_off = copy(V); round_off[2, 1] += 1e-6
    fit_round = fit_phylo_latent_gllvm(Y, species; d = 1, vcv = round_off, tip_labels = labels)
    @test isapprox(fit_round.loglik, fit.loglik; atol = 1e-6)
    far_off = copy(V); far_off[2, 1] += 1e-4
    perm = [6, 5, 4, 3, 2, 1]
    @test_throws r"entries \[5, 6\] and \[6, 5\] differ" fit_phylo_latent_gllvm(
        Y, species; d = 1, vcv = far_off[perm, perm], tip_labels = labels[perm])
end

# The Newton polish compares the objective at the stalled point and at the Newton point. When the
# step is worth less than the objective can resolve, that comparison ranks rounding noise: on the
# 50-species fit of test_phylo_latent_twin.jl (Julia 1.13, AVX-512 OpenBLAS kernel, one BLAS thread)
# the Newton point read 4.0e-13 higher (28 rounding units) for a step worth 1.5e-13, the step was
# refused, and a fit at its optimum reported `converged = false`. The rounding is made
# deterministic here: a quadratic with value 100 (rounding unit 1.4e-14) that reads 4e-13 too high
# within 5e-9 of its minimum. The start has gradient 1.2e-5 and Newton decrement 7.2e-14.
@testset "Newton polish judges a step inside the rounding band by the gradient" begin
    A = [1000.0 0.0; 0.0 10.0]
    quad = x -> 100.0 + dot(x, A * x) / 2
    x0 = [1.2e-8, 0.0]
    gmax = (f, x) -> maximum(abs, GLLVModels._pmv_fd_gradient!(similar(x), f, x))
    band = GLLVModels._phylo_latent_rounding_band(100.0)
    @test band == 1000 * eps() * 100

    noisy = x -> quad(x) + (norm(x) < 5e-9 ? 4e-13 : 0.0)
    @test gmax(noisy, x0) > 1e-5
    theta, moved = GLLVModels._phylo_latent_polish_steps(noisy, x0, 1e-5)
    @test moved
    @test norm(theta) < 5e-9
    @test 0 < noisy(theta) - noisy(x0) <= band          # higher, but only inside the band
    @test gmax(noisy, theta) <= 1e-5 < gmax(noisy, x0)   # and the gradient gate is now met

    # A rise above the band is refused, as before.
    high = x -> quad(x) + (norm(x) < 5e-9 ? 1e-9 : 0.0)
    @test 1e-9 > band
    theta, moved = GLLVModels._phylo_latent_polish_steps(high, x0, 1e-5)
    @test !moved && theta == x0

    # Inside the band, a step that does not lower the largest gradient entry is refused.
    tilted = x -> abs(x[1]) < 5e-9 ? quad(x) + 4e-13 + 2e-5 * x[2] : quad(x)
    @test gmax(tilted, [0.0, 0.0]) > gmax(tilted, x0)
    theta, moved = GLLVModels._phylo_latent_polish_steps(tilted, x0, 1e-5)
    @test !moved && theta == x0

    # An ordinary descent step is taken as before.
    far = [1e-4, 1e-3]
    theta, moved = GLLVModels._phylo_latent_polish_steps(quad, far, 1e-5)
    @test moved && quad(theta) < quad(far) && gmax(quad, theta) <= 1e-5
end

# The second half of the same repair: the rule at the end of `_phylo_latent_newton_polish` for
# keeping the refit. Its log-likelihood can read lower by rounding noise. It is then kept only if it
# converged with a smaller gradient. `run` is stubbed, so the refit is chosen by the test and does
# not depend on the processor. The starting fit is a real one, evaluated just off the optimum with
# no iterations, then labelled as the stall that the polish acts on.
@testset "Newton polish keeps a refit inside the rounding band only if converged and flatter" begin
    Y, sp = _plrf_data()
    best = fit_phylo_latent_gllvm(Y, sp; d = 2, tree = _PLRF_NEWICK)
    off = GLLVModels.fit_precision_multivariate(Y, best.phy; rank = 2, mode = :barelowrank,
        residual_mode = :shared, species_id = best.species_id,
        start = best.parameters .+ 1e-3, iterations = 0)
    with(f; kwargs...) = GLLVModels.PrecisionMultivariateFit(
        (get(kwargs, name, getfield(f, name)) for name in fieldnames(typeof(f)))...)
    fit = with(off; converged = false, stopping_reason = :gradient_not_converged)
    @test fit.gradient_norm > 1e-5
    band = GLLVModels._phylo_latent_rounding_band(fit.loglik)
    @test fit.loglik - band / 2 < fit.loglik < fit.loglik + band / 2

    # Returns (the refit the stub offered, what the polish returned).
    function polish(; loglik, converged, gradient_norm)
        calls = Ref(0)
        refit = with(fit; loglik, converged, gradient_norm)
        out = GLLVModels._phylo_latent_newton_polish(fit,
            theta -> (calls[] += 1; @test theta != fit.parameters; refit), 1e-5)
        @test calls[] == 1
        return refit, out
    end
    flatter, steeper = fit.gradient_norm / 2, fit.gradient_norm * 2

    refit, out = polish(loglik = fit.loglik - band / 2, converged = true, gradient_norm = flatter)
    @test out === refit
    refit, out = polish(loglik = fit.loglik - 2band, converged = true, gradient_norm = flatter)
    @test out === fit
    refit, out = polish(loglik = fit.loglik - band / 2, converged = false, gradient_norm = flatter)
    @test out === fit
    refit, out = polish(loglik = fit.loglik - band / 2, converged = true, gradient_norm = steeper)
    @test out === fit
    refit, out = polish(loglik = fit.loglik + band, converged = false, gradient_norm = steeper)
    @test out === refit
end
