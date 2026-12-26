using Test
using LinearAlgebra
using Statistics
using DelimitedFiles
using StableRNGs
using GLLVModels

# Mode search for the per-trait phylogenetic scales of a `has_phy_unique`
# Gaussian fit (refs #2067, #1649, #1179). The mathematics is in
# docs/dev-log/decisions/2026-12-22-phy-unique-modes.md; the sections below
# follow its equation numbers.
#
# The property tests draw their inputs from StableRNGs, so every Julia version
# tests the same numbers. The end-to-end fits use written-out data; the two
# largest data sets are in test/fixtures/phy_unique_modes/.

# Scorecard tolerance for a log-likelihood: 1e-6 + 1e-6 * max(|R|, |Julia|).
_modes_ll_tol(a, b) = 1e-6 + 1e-6 * max(abs(a), abs(b))

# Brownian covariance of the tree ((1,2),(3,(4,5))) with unit depth, and the same
# tree with unequal tips. Their inverses have no positive off-diagonal entry.
_modes_tree5() = [1.0 0.6 0.0 0.0 0.0
                  0.6 1.0 0.0 0.0 0.0
                  0.0 0.0 1.0 0.3 0.3
                  0.0 0.0 0.3 1.0 0.7
                  0.0 0.0 0.3 0.7 1.0] .+ 0.25
_modes_tree5_uneven() = _modes_tree5() + Diagonal([0.0, 0.4, 0.1, 0.0, 0.3])

# A between-part problem with a diagonal site covariance and no fixed effects.
function _modes_diag_problem(rng, S, n)
    p = size(S, 1)
    E = Matrix(Diagonal(1.0 .+ rand(rng, p)))
    return GLLVModels._PhyBetween(E, Matrix{Float64}(S), n, randn(rng, p),
                                  zeros(p, 0), n * p * (0.5 + rand(rng)), Float64[],
                                  zeros(0, 0))
end

@testset "phylogenetic unique variance: the between-part problem" begin
    G = GLLVModels
    rng = StableRNG(20261222)
    p, n = 5, 7
    S = _modes_tree5_uneven()
    y = randn(rng, p, n) .+ 2 .* randn(rng, p)
    X = ones(p, n, 2)
    X[:, :, 2] .= reshape(1.0 .+ randn(rng, n), 1, n) .+ 0.3 .* randn(rng, p, n)

    @testset "eq. (2): the profile likelihood is the within part plus g(ρ, β)" begin
        cases = [
            (K_B = 1, K_W = 0, has_diag = false, K_phy = 0, q = 0),
            (K_B = 2, K_W = 0, has_diag = true, K_phy = 0, q = 2),
            (K_B = 1, K_W = 1, has_diag = false, K_phy = 0, q = 2),
            (K_B = 1, K_W = 0, has_diag = false, K_phy = 1, q = 0),
            (K_B = 2, K_W = 1, has_diag = true, K_phy = 1, q = 2),
        ]
        for c in cases
            spec = (q = c.q, p = p, K_B = c.K_B, K_W = c.K_W, has_diag = c.has_diag,
                    K_phy = c.K_phy, has_phy_unique = true)
            Xc = c.q > 0 ? X : nothing
            len = c.q + (c.has_diag ? 2p : 0) + G.rr_theta_len(p, c.K_B) +
                  (c.K_W > 0 ? G.rr_theta_len(p, c.K_W) : 0) + p +
                  (c.K_phy > 0 ? G.rr_theta_len(p, c.K_phy) : 0)
            params = 0.6 .* randn(rng, len)
            ρ_start = len - p - (c.K_phy > 0 ? G.rr_theta_len(p, c.K_phy) : 0)
            ρ = params[(ρ_start + 1):(ρ_start + p)]
            β = params[1:c.q]
            nll = G.gaussian_profile_nll(params, y; spec = spec, X = Xc, Σ_phy = S,
                                         profile_beta = false)
            rec = G.profile_recover(params, y; spec = spec, X = Xc, Σ_phy = S,
                                    profile_beta = false)
            b = G._phy_between(rec, y, Xc, c.q, S)
            σ² = rec.σ_eps^2
            At = rec.Λ_B * rec.Λ_B' ./ σ² + I
            c.K_W > 0 && (At += rec.Λ_W * rec.Λ_W' ./ σ²)
            c.has_diag && (At += Diagonal((rec.σ²_B .+ rec.σ²_W) ./ σ²))
            N = n * p
            rebuilt = 0.5 * (N * (log(2π) + 1 - log(N)) + (n - 1) * logdet(At) +
                             G._phy_between_obj(b, ρ, β))
            @test rebuilt ≈ nll rtol = 1e-11
        end
    end

    spec = (q = 2, p = p, K_B = 1, K_W = 0, has_diag = false, K_phy = 0,
            has_phy_unique = true)
    params = 0.6 .* randn(rng, 2 + G.rr_theta_len(p, 1) + p)
    rec = G.profile_recover(params, y; spec = spec, X = X, Σ_phy = S, profile_beta = false)
    b = G._phy_between(rec, y, X, 2, S)

    @testset "eq. (5): a coordinate move is the global minimum along the coordinate" begin
        for trial in 1:6
            ρ = 1.5 .* randn(rng, p)
            β = [mean(y), 0.4] .+ 0.3 .* randn(rng, 2)
            m = G._phy_between_mean(b, β)
            qw = G._phy_between_qw(b, β)
            g_start = G._phy_between_obj(b, ρ, β)
            for t in 1:p
                moved = copy(ρ)
                G._phy_between_sweep!(moved, b, m, qw, t:t)
                @test moved[setdiff(1:p, t)] == ρ[setdiff(1:p, t)]
                g_moved = G._phy_between_obj(b, moved, β)
                @test g_moved ≤ g_start + 1e-9
                brute = minimum(-30:0.002:30) do x
                    trial_ρ = copy(ρ)
                    trial_ρ[t] = x
                    G._phy_between_obj(b, trial_ρ, β)
                end
                @test g_moved ≤ brute + 1e-9
                @test g_moved ≥ brute - 1e-2
            end
        end
    end

    @testset "one pass carries inv(C) by rank-two updates" begin
        # A pass over all coordinates in one call, with the inverse updated in
        # place, against the same pass with the inverse rebuilt at each coordinate.
        for trial in 1:4
            ρ = 1.5 .* randn(rng, p)
            β = [mean(y), 0.4]
            m = G._phy_between_mean(b, β)
            qw = G._phy_between_qw(b, β)
            together = copy(ρ)
            G._phy_between_sweep!(together, b, m, qw)
            apart = copy(ρ)
            for t in 1:p
                G._phy_between_sweep!(apart, b, m, qw, t:t)
            end
            @test together ≈ apart rtol = 1e-8
        end
    end

    @testset "the descent never raises g and stops at a stationary point" begin
        # 40 starts: an extrapolated point that is kept without its test spoils
        # only about one descent in twenty.
        for trial in 1:40
            ρ = 1.5 .* randn(rng, p)
            β = [mean(y), 0.4] .+ randn(rng, 2)
            g_start = G._phy_between_obj(b, ρ, β)
            g_end = G._phy_between_descend!(ρ, β, b; maxcycle = 2000, tol = 1e-14)
            @test g_end ≤ g_start
            @test g_end == G._phy_between_obj(b, ρ, β)
            h = 1e-5
            for k in 1:(p + 2)
                up = (copy(ρ), copy(β)); dn = (copy(ρ), copy(β))
                if k ≤ p
                    up[1][k] += h; dn[1][k] -= h
                else
                    up[2][k - p] += h; dn[2][k - p] -= h
                end
                slope = (G._phy_between_obj(b, up...) - G._phy_between_obj(b, dn...)) / (2h)
                @test abs(slope) ≤ 1e-4
            end
        end
    end

    @testset "the default descent reaches the end when Σ_phy is strongly correlated" begin
        # Correlation 0.99 between all traits. Without the extrapolated point the
        # default 30 cycles stop 7e-3 above the end of a long descent, and one
        # cycle stops 0.2 above it.
        ybar = [1.0, 2.0, 0.5, 1.5, 3.0]
        S99 = 0.99 .* ones(5, 5) .+ 0.01 .* Matrix(1.0I, 5, 5)
        b99 = G._PhyBetween(Matrix(1.0I, 5, 5), S99, 100, ybar, zeros(5, 0), 500.0,
                            Float64[], zeros(0, 0))
        short = 0.5 .* ybar; long = copy(short)
        g_short = G._phy_between_descend!(short, Float64[], b99)
        g_long = G._phy_between_descend!(long, Float64[], b99; maxcycle = 20_000, tol = 0.0)
        @test g_short ≤ g_long + 1e-6
    end

    @testset "real roots of a cubic" begin
        @test sort(G._real_cubic_roots(1.0, -6.0, 11.0, -6.0)) ≈ [1.0, 2.0, 3.0]
        @test G._real_cubic_roots(2.0, 0.0, 2.0, 4.0) ≈ [-1.0]
        @test sort(G._real_cubic_roots(0.0, 1.0, -3.0, 2.0)) ≈ [1.0, 2.0]
        @test G._real_cubic_roots(0.0, 0.0, 2.0, -3.0) ≈ [1.5]
        @test isempty(G._real_cubic_roots(0.0, 1.0, 0.0, 1.0))
        @test isempty(G._real_cubic_roots(0.0, 0.0, 0.0, 0.0))
    end
end

@testset "phylogenetic unique variance: which sign pattern is best" begin
    G = GLLVModels
    rng = StableRNG(1222)

    @testset "eq. (7): tree covariance, diagonal site covariance, any noise level" begin
        # Giving every scale the sign of its trait mean never raises g.
        for S in (_modes_tree5(), _modes_tree5_uneven())
            Sinv = inv(S)
            @test all(Sinv[i, j] ≤ 1e-12 for i in 1:5, j in 1:5 if i != j)
            for trial in 1:50
                b = _modes_diag_problem(rng, S, rand(rng, (3, 10, 60)))
                ρ = exp(2 * randn(rng)) .* randn(rng, 5)
                aligned = abs.(ρ) .* sign.(b.ybar)
                @test G._phy_between_obj(b, aligned, Float64[]) ≤
                      G._phy_between_obj(b, ρ, Float64[]) + 1e-9
            end
        end
    end

    @testset "eq. (6): strong signal, no negative entry in Σ_phy" begin
        # -2 log-likelihood of one draw at the best scales of pattern s is
        # const - 2 sum(log, v_s); s = 1 has the largest sum.
        for trial in 1:5
            B = rand(rng, 5, 7)
            S = B * B' + 0.5I
            top = sum(log, G._phy_unique_mean_scale(S))
            for code in 1:15
                s = [isodd(code >> (t - 1)) ? -1.0 : 1.0 for t in 1:5]
                @test sum(log, G._phy_unique_mean_scale(s .* S .* s')) ≤ top + 1e-9
            end
        end
    end

    @testset "sign patterns offered for Σ_phy" begin
        tree = _modes_tree5()
        only_one = G._phy_unique_sign_patterns(tree)
        @test length(only_one) == 1
        @test only_one[1][1] == ones(5)
        @test only_one[1][2] == G._phy_unique_mean_scale(tree)
        # a tree covariance with the signs of traits 2 and 4 turned: the best
        # pattern is the turn itself, and it is among the candidates
        s = [1.0, -1.0, 1.0, -1.0, 1.0]
        turned = G._phy_unique_sign_patterns(s .* tree .* s')
        @test turned[1][1] == ones(5)
        hit = findfirst(q -> q[1] == s || q[1] == -s, turned)
        @test hit !== nothing
        @test turned[hit][2] ≈ G._phy_unique_mean_scale(tree)
    end

    @testset "candidates for a Σ_phy with negative entries" begin
        # The signs of the four leading eigenvectors are offered, and one more
        # pattern that no single flip improves. For this matrix that one is the
        # best of all 32 patterns and none of the four eigenvectors has it.
        S = [ 1.0  -0.1  -0.11  0.36  0.36 -0.35
             -0.1   1.0  -0.01 -0.18  0.04 -0.31
             -0.11 -0.01  1.0  -0.36  0.57 -0.05
              0.36 -0.18 -0.36  1.0  -0.38 -0.21
              0.36  0.04  0.57 -0.38  1.0  -0.01
             -0.35 -0.31 -0.05 -0.21 -0.01  1.0]
        pats = G._phy_unique_sign_patterns(S)
        offered(s) = any(q -> q[1] == s || q[1] == -s, pats)
        vecs = eigen(Symmetric(S)).vectors
        leading = [sign.(vecs[:, 7 - k]) for k in 1:4]
        @test all(offered, leading)
        size_of(s) = sum(log, G._phy_unique_mean_scale(s .* S .* s'))
        all_patterns = [[1.0; [isodd(code >> (t - 1)) ? -1.0 : 1.0 for t in 1:5]] for code in 0:31]
        best = all_patterns[argmax(size_of.(all_patterns))]
        @test offered(best)
        @test !any(s -> s == best || s == -best, leading)
        for (s, v) in pats
            @test v ≈ G._phy_unique_mean_scale(s .* S .* s')
        end
    end

    @testset "shifts of a pencil visit each sign pattern once" begin
        m0 = [1.0, -2.0, 3.0]; d = [1.0, 1.0, 1.0]
        @test G._phy_pencil_shifts(m0, d, Inf) == [-7.0, 2.0, 8.0]
        @test G._phy_pencil_shifts(m0, d, 1.5) == [2.0]
        @test isempty(G._phy_pencil_shifts(m0, d, 0.5))
        @test isempty(G._phy_pencil_shifts(m0, zeros(3), Inf))
        pats = [sign.(m0 .- c .* d) for c in G._phy_pencil_shifts(m0, d, Inf)]
        @test allunique(pats)
        @test !(sign.(m0) in pats)
    end
end

@testset "phylogenetic unique variance: starts of the search" begin
    G = GLLVModels
    rng = StableRNG(2067)

    @testset "every sign pattern of Σ_phy gets the closed form and the shifts" begin
        s = [1.0, -1.0, 1.0, -1.0, 1.0]
        S = s .* _modes_tree5() .* s'
        pats = G._phy_unique_sign_patterns(S)
        @test length(pats) ≥ 2
        n = 9; σ = 0.8; β0 = [0.1]
        ybar = [0.5, -1.0, 2.0, 0.2, -0.7]
        b = G._PhyBetween(Matrix(1.0I, 5, 5), S, n, ybar, ones(5, 1), 30.0, [0.0], ones(1, 1))
        Λ = reshape([0.5, -0.2, 0.5, 0.4, -0.4], 5, 1)
        m0 = ybar .- β0[1]
        cx = G._phy_pencil_shifts(m0, ones(5), Inf)
        cl = G._phy_pencil_shifts(m0, Λ[:, 1], 4 / sqrt(n))
        @test length(cx) == 5
        @test cl ≈ [0.525, 1.4]
        starts = G._phy_between_starts(b, σ, β0, Λ, pats)
        per = 1 + length(cx) + length(cl)
        @test length(starts) == length(pats) * per
        for (i, (sp, vp)) in enumerate(pats)
            block = starts[((i - 1) * per + 1):(i * per)]
            @test block[1][1] ≈ sp .* m0 ./ (σ .* vp)
            @test block[1][2] == β0
            for (k, c) in enumerate(cx)
                ρ, β = block[1 + k]
                @test β ≈ β0 .+ c
                @test ρ ≈ sp .* (m0 .- c) ./ (σ .* vp)
            end
            for (k, c) in enumerate(cl)
                ρ, β = block[1 + length(cx) + k]
                @test β == β0
                @test ρ ≈ sp .* (m0 .- c .* Λ[:, 1]) ./ (σ .* vp)
            end
        end
    end

    @testset "loadings from the within-site scatter do not see the trait means" begin
        p, n, K, q = 5, 9, 1, 2
        y = randn(rng, p, n)
        x1 = randn(rng, n)
        X = ones(p, n, 2)
        X[:, :, 2] .= reshape(x1, 1, n)
        rr = G.rr_theta_len(p, K)
        params = randn(rng, q + rr + p)
        β_range = 1:q
        b_range = (q + 1):(q + rr)
        out = G._phy_unique_within_params(params, y, X, K, β_range, b_range)
        keep = setdiff(eachindex(params), b_range)
        @test out[keep] == params[keep]
        resid = y .- params[2] .* reshape(x1, 1, n)
        Λ, σ = G.ppca_init(resid .- mean(resid, dims = 2), K)
        @test out[b_range] ≈ G.pack_lambda(Λ ./ σ)
        # a constant added to each trait, as the phylogenetic draw is, changes nothing
        shifted = G._phy_unique_within_params(params, y .+ 3 .* randn(rng, p), X, K,
                                              β_range, b_range)
        @test shifted[b_range] ≈ out[b_range] rtol = 1e-8
        # the slope of the site covariate does
        other = copy(params)
        other[2] += 1.0
        moved = G._phy_unique_within_params(other, y, X, K, β_range, b_range)
        @test !(moved[b_range] ≈ out[b_range])
    end
end

@testset "phylogenetic unique variance: the fit reaches the better mode" begin
    # Reference log-likelihoods are from gllvmTMB 0.9.3 (R 4.6.1) on the same
    # numbers, with `value ~ F + phylo_latent(sp, d = 1, vcv = A, unique = FALSE) +
    # latent(0 + trait | site, d = K, unique = FALSE)`, F being `0`, `1` or
    # `1 + x1`, nlminb at rel.tol = 1e-14, and the better of `n_init = 1` and
    # `n_init = 10`. Rows are traits and columns are sites. The data are written
    # out because a seeded draw differs between Julia versions. Before the mode
    # search every one of these fits came back converged at the lower value
    # given with it.
    G = GLLVModels

    # The closed-form restart (refs #2067) always runs before the search, and on some
    # of these data it reaches the better mode first. `moved_to` therefore accepts
    # either stage in the fit, and then runs the search alone from the fit that was in
    # hand before the closed-form restart: that must reach the reference as well, so
    # every data set still tests the search. It returns the number of search restarts.
    function moved_to(fit, ll_R, Y, S, X, K)
        @test fit.converged
        @test abs(fit.logLik - ll_R) ≤ _modes_ll_tol(fit.logLik, ll_R)
        stages = collect(optimizer_info(fit).stages)
        @test any(st -> st.name in (:phy_saddle_escape, :phy_mode_search) && st.accepted,
                  stages)
        @test fit.optim_result === last(filter(st -> st.accepted, stages)).result
        p = size(Y, 1)
        q = X === nothing ? 0 : size(X, 3)
        spec = (q = q, p = p, K_B = K, K_W = 0, has_diag = false, K_phy = 0,
                has_phy_unique = true)
        nll(θ) = G.gaussian_profile_nll(θ, Y; spec = spec, X = X, Σ_phy = S,
                                        profile_beta = false)
        rr = G.rr_theta_len(p, K)
        θ = copy(G.Optim.minimizer(fit.optim_result))
        @test -nll(θ) ≈ fit.logLik rtol = 1e-10
        again = G._phy_unique_mode_candidate(θ, Y, X, spec, S, 1:q,
                                             (q + rr + 1):(q + rr + p),
                                             G._phy_unique_sign_patterns(S))
        @test again === nothing || nll(again) ≥ nll(θ) - 1e-8

        # The search alone, from the fit before the closed-form restart.
        i_cf = findlast(st -> st.name === :phy_saddle_escape, stages)
        before = last(filter(st -> st.accepted, stages[1:(i_cf - 1)])).result
        x = copy(G.Optim.minimizer(before))
        @test -nll(x) < ll_R - 1e-3
        restarts = 0
        pats = G._phy_unique_sign_patterns(S)
        while restarts < 5
            found = nothing
            for start in (x, G._phy_unique_within_params(x, Y, X, K, 1:q,
                                                         (q + 1):(q + rr)))
                c = G._phy_unique_mode_candidate(start, Y, X, spec, S, 1:q,
                                                 (q + rr + 1):(q + rr + p), pats)
                if c !== nothing && nll(c) < nll(x) - 1e-8
                    found = c
                    break
                end
            end
            found === nothing && break
            r = G.Optim.optimize(nll, found, G.Optim.LBFGS(),
                                 G.Optim.Options(g_tol = 1e-8, iterations = 1000);
                                 autodiff = :forward)
            G.Optim.minimum(r) < nll(x) - 1e-8 || break
            x = copy(G.Optim.minimizer(r))
            restarts += 1
        end
        @test restarts ≥ 1
        @test abs(-nll(x) - ll_R) ≤ _modes_ll_tol(nll(x), ll_R)
        return restarts
    end

    @testset "no fixed effects: a tree with a root edge, 8 traits, 12 sites" begin
        # Without the search: logLik -34.147838. gllvmTMB: -33.339736 with one start
        # and with ten.
        Y = [
             0.156   0.223   0.506   0.352   0.124   0.223   0.402  -0.004    0.17   0.617  -0.016  -0.343
            -0.818  -1.317    0.33   0.328  -0.841  -1.665  -1.584  -1.521   0.437  -2.842   1.003   1.866
            -0.178  -0.442  -1.236  -0.636  -0.387   0.824   0.946  -0.211   -0.96   1.491  -0.728  -1.957
            -1.276  -1.847   0.547    0.42  -0.999  -2.152  -2.002  -1.827   0.216  -3.733   0.344   2.378
            -1.007   -0.78  -0.123   0.117  -0.173  -0.666  -1.038  -0.446  -0.444  -1.185  -0.056   0.329
             0.715   1.435  -0.375  -0.769   0.312   2.279   2.154   1.932  -0.723   4.148  -0.757  -2.061
             0.941   0.661  -0.227   -0.42   0.412   1.626   1.626   1.306  -0.451   2.396  -0.288  -0.887
             0.206   0.412  -0.427   0.045  -0.329  -0.026   0.305  -0.066  -0.091   0.382  -0.389  -0.608
        ]
        S = [
            1.2838  1.0237  0.2838  0.2838  0.2838  1.2552  1.0237  0.2838
            1.0237  1.2838  0.2838  0.2838  0.2838  1.0237  1.2268  0.2838
            0.2838  0.2838  1.2838  1.1516  1.2632  0.2838  0.2838  0.7955
            0.2838  0.2838  1.1516  1.2838  1.1516  0.2838  0.2838  0.7955
            0.2838  0.2838  1.2632  1.1516  1.2838  0.2838  0.2838  0.7955
            1.2552  1.0237  0.2838  0.2838  0.2838  1.2838  1.0237  0.2838
            1.0237  1.2268  0.2838  0.2838  0.2838  1.0237  1.2838  0.2838
            0.2838  0.2838  0.7955  0.7955  0.7955  0.2838  0.2838  1.2838
        ]
        X = nothing
        ll_R = -33.3397360686
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, X = X)
        moved_to(fit, ll_R, Y, S, X, 1)
    end

    @testset "an intercept: the better mode has another intercept" begin
        # Without the search: logLik -34.179421, which is also where gllvmTMB stops
        # with one start (-34.179421). With ten starts it reports -33.764094.
        Y = [
             2.819   1.812   2.761   2.501    2.23   1.616   3.072   2.395   4.895   2.673   2.993   1.837
              0.01    0.32  -0.003  -0.921   0.077   0.743  -0.832   0.167  -1.605  -0.463   -0.79   0.443
             0.761   0.971   1.053   0.563    0.39     0.6   1.248    1.09   1.067   0.642   1.062   1.005
            -0.499  -0.635   -0.23  -0.649  -0.262  -0.955  -0.056  -0.112  -0.124   -0.57   0.156  -0.199
            -0.334   -0.62  -0.496    -0.1  -0.564   -0.26    0.14    -0.1  -0.278   0.346   0.294  -0.144
             1.418   1.245   1.254   1.227   0.717   1.078   1.607   0.856   0.916   1.182   1.611   1.546
        ]
        S = [
               1.0  0.3036     0.0  0.0426  0.0426  0.0426
            0.3036     1.0     0.0  0.0426  0.0426  0.0426
               0.0     0.0     1.0     0.0     0.0     0.0
            0.0426  0.0426     0.0     1.0  0.8097  0.8097
            0.0426  0.0426     0.0  0.8097     1.0  0.8213
            0.0426  0.0426     0.0  0.8097  0.8213     1.0
        ]
        X = ones(size(Y, 1), size(Y, 2), 1)
        ll_R = -33.7640938266
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, X = X)
        moved_to(fit, ll_R, Y, S, X, 1)
    end

    @testset "Σ_phy with negative entries" begin
        # Without the search: logLik -47.261914. gllvmTMB: -47.208199 with one start,
        # -46.942662 with ten.
        Y = [
             1.638   1.213   1.578   1.611   2.151   1.804   1.659   1.698   1.127   1.871   1.624   1.971   1.329   1.249   1.578   1.488
              -3.5  -3.611  -2.694   -3.16  -1.675  -1.696    -2.3   -2.14  -3.914  -2.259  -2.405  -2.264  -2.553  -2.773  -1.966  -2.818
            -2.465  -2.575   -3.01  -3.341  -3.637  -3.581  -3.611  -3.114  -1.963  -3.509  -2.447  -2.863  -3.484  -3.209  -3.583  -3.284
            -0.731  -1.134  -0.237  -0.245  -0.471  -0.091   -0.62  -0.965  -0.711  -0.704  -0.603  -0.128  -0.716  -0.087  -0.551  -0.901
            -0.566  -0.289  -1.853  -1.318  -1.924  -2.674  -2.305  -1.746  -0.129  -2.288  -1.347  -1.565  -1.493    -1.6  -2.152  -1.379
            -1.505   -1.97  -0.423  -1.167  -0.065   -0.11   0.133   0.175  -2.027   0.398   -1.45  -0.188  -0.953  -0.231  -0.141  -0.112
        ]
        S = [
                1.0  -0.6194  -0.4544    0.587  -0.0601   0.4852
            -0.6194      1.0   0.2315  -0.5228  -0.0582  -0.4469
            -0.4544   0.2315      1.0   0.0449   0.3097   0.0788
              0.587  -0.5228   0.0449      1.0   0.3847    0.804
            -0.0601  -0.0582   0.3097   0.3847      1.0     0.37
             0.4852  -0.4469   0.0788    0.804     0.37      1.0
        ]
        X = nothing
        ll_R = -46.9426615255
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, X = X)
        moved_to(fit, ll_R, Y, S, X, 1)
    end

    @testset "an intercept and a site covariate" begin
        # Without the search: logLik -89.021575. gllvmTMB: -119.813051 with one start,
        # -88.558258 with ten.
        Y = [
             2.171   3.039  -1.073  -4.083   0.262   0.871   0.821    1.45   0.121   1.442  -0.422   -0.46
             3.734   3.356   5.221   3.839    3.23    3.54   4.405   4.153   3.435   2.198   1.772   3.875
             1.066    1.47   1.757   2.156   1.942   0.813   1.018    1.61   2.213   1.884   0.947    2.84
            -2.904  -1.664  -0.224  -1.476   -2.38  -2.278  -0.911  -2.492  -1.882   -1.97  -2.211   -2.22
             1.988   1.296   1.356  -1.307  -0.068    1.49   0.847   0.052   0.173   0.757  -0.678  -0.115
             3.849   3.931     4.2   2.599   3.908   3.024   3.837   3.212   3.959   3.162   4.837   3.724
        ]
        S = [
            1.5829     0.0  0.1502     0.0     0.0  0.3845
               0.0  1.0413     0.0  0.5528  0.2031     0.0
            0.1502     0.0   1.385     0.0     0.0  0.1502
               0.0  0.5528     0.0  1.3385  0.2031     0.0
               0.0  0.2031     0.0  0.2031  1.0352     0.0
            0.3845     0.0  0.1502     0.0     0.0  1.5667
        ]
        x1 = [1.713, 0.513, 1.838, -0.579, -0.043, -0.055, 1.904, 0.094, 1.097, 0.041, -0.608, 0.384]
        X = ones(size(Y, 1), size(Y, 2), 2)
        X[:, :, 2] .= reshape(x1, 1, :)
        ll_R = -88.55825842
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, X = X)
        moved_to(fit, ll_R, Y, S, X, 1)
    end

    @testset "a mode that shows only at the second site covariance" begin
        # Without the search: logLik -65.350003, which is also where gllvmTMB stops
        # with one start (-65.350003). With ten starts it reports -64.468180. The
        # search at the fitted site covariance finds nothing here: with that
        # search alone the fit stays at -65.350003.
        Y = [
             0.969   2.008   1.536   0.593   0.653   0.385   1.128   0.224  -0.078  -0.365  -2.108   0.737
             1.403   1.258   1.278   0.249   1.429   0.249   2.002   0.547  -0.266  -0.091  -1.257  -0.244
            -1.586  -3.133  -3.447  -1.268  -2.909  -0.438  -2.592  -0.864   0.272   -0.38  -0.603   0.044
             1.069  -0.761  -0.293  -1.841  -1.807  -0.069   0.263   0.429   0.474  -1.995  -5.208   2.232
            -1.894  -2.559  -1.944  -0.351  -1.179  -1.055  -2.132  -0.928  -0.765   1.009   2.652  -0.646
            -0.484  -0.523  -0.488    0.68  -0.117   0.379  -1.314  -0.015   0.414   1.377    3.43  -0.473
        ]
        S = [
            1.4489     0.0     0.0     0.0     0.0  0.6992
               0.0  1.2534  0.7583  0.8754   0.839     0.0
               0.0  0.7583   1.484  0.7583  0.7583     0.0
               0.0  0.8754  0.7583  1.3724   0.839     0.0
               0.0   0.839  0.7583   0.839  1.1891     0.0
            0.6992     0.0     0.0     0.0     0.0   1.581
        ]
        X = ones(size(Y, 1), size(Y, 2), 1)
        ll_R = -64.4681800049
        fit = fit_gaussian_gllvm(Y; K = 2, has_phy_unique = true, Σ_phy = S, X = X)
        moved_to(fit, ll_R, Y, S, X, 2)
    end

    @testset "a second restart: 3 traits, 7 sites" begin
        # Without the search: logLik -15.087450. gllvmTMB: -11.017855 with one start
        # and with ten. With one search restart the fit stops at -11.081513; the
        # search from there finds a second point below it.
        Y = [
              0.92   1.03   0.51   1.18   0.96   0.43   0.75
             -4.63  -4.29  -3.03  -4.33  -3.97  -2.25  -4.65
             -1.36  -1.25  -0.89  -1.87  -1.22  -0.25  -1.55
        ]
        S = [
                1.0  -0.4521  -0.4521
            -0.4521      1.0  -0.4521
            -0.4521  -0.4521      1.0
        ]
        x1 = [-0.87, 1.01, 1.11, 0.49, 0.59, 0.47, -0.18]
        X = ones(size(Y, 1), size(Y, 2), 2)
        X[:, :, 2] .= reshape(x1, 1, :)
        ll_R = -11.0178554099
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, X = X)
        @test moved_to(fit, ll_R, Y, S, X, 1) ≥ 2
    end

    @testset "has_diag: the second site covariance is laid out correctly" begin
        # The two diagonal blocks sit before Λ_B in the parameter vector. Without the
        # search, or with the loadings of the second site covariance written to the
        # wrong place, the fit stops at logLik -83.615741. gllvmTMB with
        # `latent(0 + trait | site, d = 2, unique = TRUE)` also stops there with one
        # start and with ten; with 50 starts it reports -83.115849.
        Y = [
            -7.12  -9.41   -6.5  -6.97  -8.73  -9.39  -8.63  -7.74  -7.39  -10.61  -9.21  -7.45  -7.65
             2.37   4.96    0.3  -0.03   4.55  -0.75   1.72   4.24   1.14   -1.31   3.49  -0.54   0.44
            -0.37  -4.52   0.16  -0.71  -5.98  -1.63  -2.62  -3.64  -2.57   -1.17  -4.39   0.06  -0.87
            -0.65   0.69   0.08  -0.76   1.17   0.58   0.32  -1.86  -0.41    1.89   1.02  -0.47   -0.5
        ]
        S = [
            6.5326  0.0055     0.0  0.0012
            0.0055  0.0322     0.0  0.0026
               0.0     0.0  0.1362     0.0
            0.0012  0.0026     0.0  0.0014
        ]
        ll_R = -83.1158489796
        fit = fit_gaussian_gllvm(Y; K = 2, X = ones(4, 13, 1), has_diag = true,
                                 has_phy_unique = true, Σ_phy = S)
        @test fit.converged
        @test abs(fit.logLik - ll_R) ≤ _modes_ll_tol(fit.logLik, ll_R)
        @test count(st -> st.name === :phy_mode_search && st.accepted,
                    optimizer_info(fit).stages) ≥ 1
    end

    @testset "a failure in the search does not lose the fit in hand" begin
        # Two trait correlation matrices that are not positive definite (smallest
        # eigenvalues -0.030 and -0.251), as rounding or a pairwise estimate can give.
        # The stages before the search return a converged fit. The restart of the
        # search then reaches scales at which a covariance cannot be factorised; that
        # must not turn the fit into an error. The log-likelihoods are those of the
        # source before the search.
        Y1 = [
             0.59  -0.94   0.62  -0.33  -0.36   0.26   0.16   1.18   0.07
             1.25   0.76   1.69  -0.04   0.74   0.54   0.98   0.33   0.94
            -1.20   2.25   0.53   1.62   0.04   0.24   0.96   0.90   0.19
             1.67   0.47   1.34   2.38  -0.12   1.63   1.92   0.55   0.66
        ]
        S1 = [
             1.00  -0.44   0.43  -0.51
            -0.44   1.00   0.14  -0.23
             0.43   0.14   1.00   0.24
            -0.51  -0.23   0.24   1.00
        ]
        Y2 = [
             0.12  -0.37  -0.12  -0.52   0.56  -0.55  -4.38
             1.84   0.44   1.26  -1.18   1.34   1.38  -5.45
             0.07   0.94  -0.21   1.46  -1.54  -2.01   4.04
            -0.40   0.53  -0.94  -0.94   0.78   1.22  -1.77
        ]
        S2 = [
             1.00   0.71   0.06  -0.39
             0.71   1.00   0.66  -0.90
             0.06   0.66   1.00   0.16
            -0.39  -0.90   0.16   1.00
        ]
        for (Y, S, ll) in ((Y1, S1, -41.6182697), (Y2, S2, -40.0701929))
            @test eigmin(S) < -0.02
            fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S)
            @test fit.converged
            @test fit.logLik ≥ ll - 1e-5
        end
    end

    # Two parts of the search matter only with 10 or more traits in the
    # measurements, so their data sets are read from files (rows are traits).
    fixture(name) = readdlm(joinpath(@__DIR__, "..", "fixtures", "phy_unique_modes", name),
                            ',', Float64)

    @testset "a descent that needs a larger start: 12 traits, 120 sites" begin
        # Without the search: logLik -614.944709. gllvmTMB: -614.660417 with one start
        # and with ten. The better mode has the signs of the trait means and scales
        # 2.3 to 2.6 times the closed-form start. g has one minimum in this sign
        # pattern, in a long narrow valley: the descent from the closed-form start
        # stops on the way, above the fit, and a start with larger sizes gets there.
        # Σ_phy has two groups of identical tips here (rank 2). On such matrices
        # gllvmTMB ends about 1.4e-4 below this fitter, inside the tolerance.
        Y = fixture("size_y.csv")
        S = fixture("size_S.csv")
        @test size(Y) == (12, 120)
        @test S == S' && rank(S) == 2
        ll_R = -614.660416829
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S)
        moved_to(fit, ll_R, Y, S, nothing, 1)
    end

    @testset "a turn at the fit: Σ_phy with negative entries, 10 traits, 80 sites" begin
        # Without the search: logLik -346.160860. gllvmTMB: -345.530639 with one start
        # and with ten. No start of the search ends below the fit here; turning signs
        # at the fit and descending from there does.
        Y = fixture("turn_y.csv")
        S = fixture("turn_S.csv")
        @test size(Y) == (10, 80)
        @test S == S' && any(<(0), S)
        ll_R = -345.530638622
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S)
        moved_to(fit, ll_R, Y, S, nothing, 1)
    end
end
