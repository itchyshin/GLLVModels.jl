# A finished fit at a limit of the model says `converged = false`, but its log-likelihood can be
# compared, so `select_lv` keeps it as a candidate. A failed search, or a limit at which the
# likelihood has no upper bound, cannot be chosen.
using GLLVModels, Test, Random, LinearAlgebra, StableRNGs, Logging, Statistics
using Distributions: Normal, Poisson, Gamma

_sl5_quiet(f) = with_logger(f, NullLogger())
_sl5_message(sel, K) = only(a.message for a in sel.attempts if a.K == K)

# Six traits, two factors.
function _sl5_gaussian(; p = 6, n = 80, seed = 5)
    rng = StableRNG(seed)
    Λ = [0.9 0.1; 0.7 -0.6; -0.8 0.5; 0.6 0.8; 0.2 0.9; -0.5 -0.7][1:p, :]
    return Λ * randn(rng, 2, n) .+ 0.6 .* randn(rng, p, n)
end

@testset "a species with only zeros does not stop select_lv" begin
    rng = StableRNG(3)
    z = randn(rng, 50)
    Y = [rand(rng) < 0.2 ? 0 : rand(rng, Poisson(exp(0.7 + 0.5 * (-1)^t * z[s]))) for t in 1:4, s in 1:50]
    Y[3, :] .= 0
    for (family, fitter) in ((ZIPoisson(), fit_zip_gllvm), (ZINegBin(), fit_zinb_gllvm),
                             (HurdlePoisson(), fit_hurdle_poisson_gllvm))
        sel = _sl5_quiet(() -> select_lv(Y; family = family, Kmax = 2))
        # the same choice as without the rule
        plain = _sl5_quiet(() -> select_lv(Y; family = family, Kmax = 2,
            _fitter = (Y; family, K, kw...) -> fitter(Y; K = K, _warn_zero_columns = false, kw...)))
        @test sel.best_k == plain.best_k
        @test sel.bic_sites == plain.bic_sites
        @test plain.best.converged
        @test !sel.best.converged
        @test !any(sel.converged)
        @test occursin("at a limit of the model", _sl5_message(sel, sel.best_k))
    end
    # `require_converged` asks for a finished search, which this is
    strict = _sl5_quiet(() -> select_lv(Y; family = HurdlePoisson(), Kmax = 1, require_converged = true))
    @test strict.best_k == 1
end

@testset "a Heywood trait does not stop select_lv" begin
    G = _sl5_gaussian()
    G[4, :] .*= 100
    sel = _sl5_quiet(() -> select_lv(G; family = Normal(), Kmax = 3))
    plain = _sl5_quiet(() -> select_lv(G; family = Normal(), Kmax = 3, _flag_limits = false))
    @test sel.best_k == plain.best_k
    @test sel.bic_sites == plain.bic_sites
    @test plain.best.converged
    @test convergence_status(sel.best) === :boundary
    # K left out of `fit_gllvm` uses the same sweep
    @test !_sl5_quiet(() -> fit_gllvm(G; family = Normal(), Kmax = 3)).converged

    L = exp.(G ./ 40)
    sel = _sl5_quiet(() -> select_lv(L; family = GLLVModels.Lognormal(), Kmax = 2))
    plain = _sl5_quiet(() -> select_lv(L; family = GLLVModels.Lognormal(), Kmax = 2, _flag_limits = false))
    @test sel.best_k == plain.best_k
    @test !sel.best.converged && plain.best.converged

    # Responses that two factors reproduce exactly have no residual variance: the log-likelihood
    # has no upper bound at K = 2, and only K = 1 can be chosen.
    E = _sl5_gaussian()
    F = svd(E .- mean(E; dims = 2))
    E = F.U[:, 1:2] * Diagonal(F.S[1:2]) * F.V[:, 1:2]'
    fit, at_limit = _sl5_quiet(() -> GLLVModels._with_limit_note(() -> fit_gaussian_gllvm(E; K = 2)))
    @test !fit.converged
    @test !at_limit
end

@testset "pervar = true: a unique variance at zero does not change the choice" begin
    Y = _sl5_gaussian()
    H = copy(Y)
    H[4, :] .= 0.9 .* (Y[1, :] .+ Y[2, :])   # explained by two factors, but a row of its own
    H[1, :] .+= 0.3 .* randn(StableRNG(8), 80)
    sel = _sl5_quiet(() -> select_lv(H; family = Normal(), Kmax = 2, pervar = true))
    at_limit = [a.K for a in sel.attempts if occursin("at a limit", a.message)]
    @test !isempty(at_limit)
    @test all(!sel.converged[findfirst(==(k), sel.K)] for k in at_limit)
    # the lowest criterion wins, at a limit or not
    @test sel.best_k == sel.K[argmin(sel.bic_sites)]

    # A trait with the same value everywhere: no upper bound, so no such fit can be chosen.
    C = copy(Y)
    C[3, :] .= 3.0
    fit, note = _sl5_quiet(() -> GLLVModels._with_limit_note(() -> fit_gaussian_pervar_gllvm(C; K = 1)))
    @test !fit.converged
    @test !note
    @test_throws ErrorException _sl5_quiet(() -> select_lv(C; family = Normal(), Kmax = 2, pervar = true))
    # the same trait with a fixed residual variance has a proper maximum
    fit, note = _sl5_quiet(() -> GLLVModels._with_limit_note(
        () -> fit_gaussian_pervar_gllvm(C; K = 1, fixed_residual_sd = 0.2, method = :lbfgs)))
    @test note == !fit.converged
end

@testset "one trial per cell, and one shape per trait" begin
    rng = StableRNG(11)
    z = randn(rng, 80)
    B = [rand(rng) < 1 / (1 + exp(-0.9 * (-1)^t * z[s])) ? 1 : 0 for t in 1:5, s in 1:80]
    sel = _sl5_quiet(() -> select_lv(B; family = GLLVModels.BetaBinom(), Kmax = 1, N = ones(Int, 5, 80)))
    @test sel.best_k == 1
    @test !sel.best.converged

    # The note for a shape that ran away: yes for a trait the latent variables fit exactly, no
    # for a trait without spread.
    Y = [rand(rng, Gamma(3.0, 1 / 3)) for t in 1:3, s in 1:40]
    note(Y, α) = begin
        f = GammaGroupedFit(vec(mean(log.(Y); dims = 2)), zeros(3, 1), α, [1, 2, 3], LogLink(), -1.0, true, 3)
        GLLVModels._with_limit_note(() -> GLLVModels._note_grouped_runaway(f, f.α, Y))[2]
    end
    @test note(Y, [2.0, 1e14, 2.0])
    Y[2, :] .= 1.7
    @test !note(Y, [2.0, 1e14, 2.0])
end

@testset "the note" begin
    N = GLLVModels
    @test N._note_fit_at_limit() === nothing          # nobody asked: nothing happens
    @test N._with_limit_note(() -> 1) == (1, false)
    @test N._with_limit_note(() -> (N._note_fit_at_limit(); 2)) == (2, true)
    @test N._with_limit_note(() -> 3) == (3, false)   # nothing left over from the call before
    # rows that are independent, a combination of two others, and constant
    R = randn(StableRNG(1), 3, 30)
    len = vec(sqrt.(sum(abs2, R; dims = 2)))
    @test N._zero_residual_bounded(R, len)
    @test !N._zero_residual_bounded(vcat(R, R[1:1, :] .- 2 .* R[2:2, :]), vcat(len, 1.0))
    @test !N._zero_residual_bounded(vcat(R, zeros(1, 30)), vcat(len, 1.0))
end
