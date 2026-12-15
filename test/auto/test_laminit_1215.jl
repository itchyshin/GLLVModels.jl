using GLLVModels, Test, Random

# Q-F13-8 (G3): a `Lambda_init` with a non-zero entry above the diagonal (K >= 2) is refused by the
# six private phylo xlv fitters. On main `pack_lambda` kept the lower triangle only, so the start was
# silently changed (supplied Lambda[1, :] = [0.3, 0.4] came back as [0.3, 0.0] with iterations = 0).

@testset "phylo xlv Lambda_init above the diagonal (Q-F13-8)" begin
    G = GLLVModels
    phy = G.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p = phy.n_leaves; n = 12
    rng = MersenneTwister(5)
    X_lv = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    Lam_bad = [0.3 0.4; -0.2 0.2; 0.25 0.1; -0.1 0.3; 0.2 -0.2; -0.3 0.1]   # [1, 2] = 0.4
    Lam_ok = copy(Lam_bad); Lam_ok[1, 2] = 0.0
    al = reshape([0.4, -0.3], 1, 2)
    Yc = rand(rng, 0:6, p, n); Nb = fill(5, p, n); Yb = rand(rng, 0:5, p, n)
    Yg = exp.(randn(rng, p, n)); Ybe = clamp.(rand(rng, p, n), 0.02, 0.98); Yo = rand(rng, 1:4, p, n)
    kw(L) = (K = 2, X_lv = X_lv, Lambda_init = L, alpha_lv_init = al, iterations = 0)
    calls = (
        "poisson"  => L -> G._fit_phylo_poisson_xlv(Yc, phy; kw(L)...),
        "binomial" => L -> G._fit_phylo_binomial_xlv(Yb, Nb, phy; kw(L)...),
        "nb"       => L -> G._fit_phylo_nb_xlv(Yc, phy; kw(L)...),
        "gamma"    => L -> G._fit_phylo_gamma_xlv(Yg, phy; kw(L)...),
        "beta"     => L -> G._fit_phylo_beta_xlv(Ybe, phy; kw(L)...),
        "ordinal"  => L -> G._fit_phylo_ordinal_xlv(Yo, phy; kw(L)..., tau_init = [-1.0, 0.0, 1.0]),
    )
    for (name, f) in calls
        err = try f(Lam_bad); nothing catch e e end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("Lambda_init[1, 2]", err.msg)
        # a lower-triangular start is untouched and returned as supplied
        r = f(Lam_ok)
        @test r.Lambda[1, :] == Lam_ok[1, :]
    end
    # K = 1 has no entry above the diagonal
    @test G._fit_phylo_poisson_xlv(Yc, phy; K = 1, X_lv = X_lv, Lambda_init = reshape(Lam_ok[:, 1], p, 1),
                                   alpha_lv_init = reshape([0.4], 1, 1), iterations = 0) isa NamedTuple
end
