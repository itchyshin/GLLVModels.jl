# `reml = true` for groupings, per-trait random slopes and column coefficients, against
# gllvmTMB's REML fits and dense formulas that share no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_terms.jl
using Test, GLLVModels, LinearAlgebra
using ForwardDiff, JSON3, StableRNGs, SparseArrays, Statistics
import StatsModels
using Logging: with_logger, NullLogger
using Distributions: Poisson

_rt_quiet(f) = with_logger(f, NullLogger())

# Minus the dense restricted log-likelihood at given covariances. `parts` holds (Σ, group, w)
# per term, with group(t, i) and w(t, i) for trait t and column i; `x(t, i)` is a design row.
function _rt_dense(Y, parts, σ, x)
    p, n = size(Y)
    cells = [(t, i) for i in 1:n for t in 1:p if !ismissing(Y[t, i])]
    V = sum([group(a...) == group(b...) ? dot(w(a...), Σ, w(b...)) : zero(eltype(Σ))
             for a in cells, b in cells] for (Σ, group, w) in parts) + σ^2 * I
    D = reduce(vcat, [x(c...)' for c in cells])
    y = [Float64(Y[c...]) for c in cells]
    F = cholesky(Symmetric(V))
    G = cholesky(Symmetric(D' * (F \ D)))
    β = G \ (D' * (F \ y))
    r = y - D * β
    N, k = size(D)
    return ((N - k) * log(2π) + logdet(F) + logdet(G) + dot(r, F \ r)) / 2, β, inv(G)
end
_rt_unit(t, p) = [Float64(s == t) for s in 1:p]

function _rt_groups(rng; p = 3, n = 48)
    unit, cl = repeat(1:12; inner = 4), rand(rng, 1:8, n)
    Y = (randn(rng, p) * randn(rng, 1, 12) .+ 0.6 .* randn(rng, p, 12))[:, unit] .+
        0.7 .* randn(rng, p, 8)[:, cl] .+ 0.5 .* randn(rng, p, n) .+ (1:p)
    return Y, unit, cl
end
function _rt_slopes(rng; p = 3, L = 15, m = 5)
    g, n = repeat(1:L; inner = m), L * m
    x = randn(rng, n)
    Y = 0.8 .* randn(rng, p, L)[:, g] .+ (0.6 .* randn(rng, p, L))[:, g] .* x' .+
        0.5 .* randn(rng, p, n)
    return Y, g, x
end
function _rt_coefs(rng; p = 8, n = 25)
    x = randn(rng, n)
    return randn(rng, p, 2) * [0.8 0.3; 0 0.5] * [ones(n) x]' .+ 0.5 .* randn(rng, p, n), x
end
_rt_holes(rng, Y) = [rand(rng) < 0.1 ? missing : v for v in Y]
const _RT_CLUSTER = [GroupingTerm(:unit; rank = 1, unique = true), GroupingTerm(:cluster; mode = :indep)]
_rt_full = column_coef(:(1 + x | trait))
_rt_diag = column_coef(:(1 + x || trait))

@testset "REML for models with named random terms" begin
    @testset "agree with gllvmTMB's REML fits" begin
        J = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_terms.json"), String))
        for (key, r) in J.fits
            model, name = split(String(key), "__")
            d = J.data[Symbol(name)]
            p, n = maximum(d.trait), maximum(d.obs)
            Y = Matrix{Union{Missing, Float64}}(missing, p, n)
            for k in eachindex(d.value)
                d.value[k] === nothing || (Y[d.trait[k], d.obs[k]] = d.value[k])
            end
            col(v) = [v[(i - 1) * p + 1] for i in 1:n]
            x, unit = Float64.(col(d.x)), col(d.unit)
            R = r.report
            f = _rt_quiet() do
                if startswith(model, "coef")
                    term = model == "coef_full" ? _rt_full : model == "coef_diagonal" ? _rt_diag :
                        column_coef(:(0 + x | trait))
                    fit_gaussian_column_coef(Y, x, term; fixed = [ones(n) x], reml = true)
                elseif startswith(model, "slope")
                    fit_per_trait_random_slope_gaussian(Y, unit, [ones(n) x]; reml = true,
                        X = model == "slope" ? nothing : reshape(x, :, 1))
                elseif model == "dep_occasion_cluster2"
                    fit_gllvm(Y; grouping = [GroupingTerm(:unit; mode = :dep),
                        GroupingTerm(:unit_obs; mode = :indep), GroupingTerm(:cluster2; mode = :indep)],
                        unit, unit_obs = col(d.occ), cluster2 = col(d.cl2), reml = true)
                else
                    first_ = model == "indep_common" ?
                        GroupingTerm(:unit; mode = :indep, common = true) : _RT_CLUSTER[1]
                    fit_gllvm(Y; grouping = [first_, _RT_CLUSTER[2]], unit, cluster = col(d.cl),
                        reml = true)
                end
            end
            sds(k) = sqrt.(diag(f.Σ[k]))
            @testset "$key" begin
                @test f isa GaussianREMLTermsFit
                @test f.status in (:interior, :boundary)
                @test nobs(f) == r.N_observed
                @test f.reml_loglik ≈ r.logLik atol = 1e-6
                @test f.sigma_eps ≈ only(R.sigma_eps) rtol = 1e-5
                @test coef(f) ≈ Float64.(r.beta) atol = 1e-5
                if startswith(model, "coef")
                    @test vec(f.Σ[1]) ≈ Float64.(vcat(R.Sigma_b_dep)) atol = 1e-5
                elseif startswith(model, "slope")
                    @test vec([sds(1) sds(2)]') ≈ Float64.(R.sd_B_slope) rtol = 1e-6   # by trait
                elseif model == "dep_occasion_cluster2"
                    @test vec(f.Σ[1]) ≈ Float64.(R.Sigma_B) atol = 2e-5
                    @test sds(2) ≈ Float64.(R.sd_W) atol = 1e-4
                    @test sds(3) ≈ Float64.(R.sd_c2) atol = 1e-4
                else
                    S = model == "indep_common" ? zeros(p, p) : reshape(Float64.(R.Sigma_B), p, p)
                    @test f.Σ[1] ≈ S + Diagonal(Float64.(R.sd_B) .^ 2) atol = 2e-5
                    @test sds(2) ≈ Float64.(R.sd_q) rtol = 1e-4
                end
            end
        end
    end

    @testset "dense value, means and maximum: $model, missing = $miss" for miss in (false, true),
            model in (:latent_unique, :dep_common, :mean_design, :slope, :slope_X, :coef_full, :coef_diagonal)

        rng = StableRNG(11)
        if model in (:latent_unique, :dep_common, :mean_design)
            Y, unit, cl = _rt_groups(rng)
            p, n = size(Y)
            miss && (Y = _rt_holes(rng, Y))
            z = randn(rng, n)
            X = model === :mean_design ? [k == 0 ? Float64(t <= 2) : z[i] for t in 1:p, i in 1:n, k in 0:1] : nothing
            terms = model === :latent_unique ? _RT_CLUSTER :
                [GroupingTerm(:unit; mode = :dep), GroupingTerm(:cluster; mode = :indep, common = true)]
            fit(a) = fit_gllvm(Y; grouping = terms, unit, cluster = cl, X, reml = true, algorithm = a)
            parts(Σ) = [(Σ[1], (t, i) -> unit[i], (t, i) -> _rt_unit(t, p)),
                (Σ[2], (t, i) -> cl[i], (t, i) -> _rt_unit(t, p))]
            row = X === nothing ? (t, i) -> _rt_unit(t, p) : (t, i) -> X[t, i, :]
        elseif model in (:slope, :slope_X)
            Y, g, x = _rt_slopes(rng)
            p, n = size(Y)
            miss && (Y = _rt_holes(rng, Y))
            X = model === :slope ? nothing : reshape(x .+ 40, :, 1)
            fit = a -> fit_per_trait_random_slope_gaussian(Y, g, [ones(n) x]; X, reml = true, algorithm = a)
            parts = Σ -> [(Σ[k], (t, i) -> g[i], (t, i) -> (k == 1 ? 1.0 : x[i]) .* _rt_unit(t, p)) for k in 1:2]
            row = X === nothing ? (t, i) -> _rt_unit(t, p) :
                (t, i) -> [_rt_unit(t, p); X[i, 1] .* _rt_unit(t, p)]
        else
            Y, x = _rt_coefs(rng)
            p, n = size(Y)
            miss && (Y = _rt_holes(rng, Y))
            term = model === :coef_full ? _rt_full : _rt_diag
            fit = a -> fit_gaussian_column_coef(Y, x, term; fixed = [ones(n) x], reml = true, algorithm = a)
            parts = Σ -> [(Σ[1], (t, i) -> t, (t, i) -> [1.0, x[i]])]
            row = (t, i) -> [1.0, x[i]]
        end
        f, h = _rt_quiet(() -> (fit(:ai_reml), fit(:lbfgs)))
        @test f.status in (:interior, :boundary)
        @test f.converged == (f.status === :interior)
        @test f.algorithm === :ai_reml && h.algorithm === :lbfgs
        @test nobs(f) == count(!ismissing, Y)
        v, β, V = _rt_dense(Y, parts(f.Σ), f.sigma_eps, row)
        @test f.reml_loglik ≈ -v atol = 1e-7
        @test coef(f) ≈ β atol = 1e-7
        @test vcov(f) ≈ V rtol = 1e-6
        @test f.reml_loglik ≈ h.reml_loglik atol = 1e-6
        # No covariance nearby is better.
        for _ in 1:15
            Σ = [(C = I + 0.02 .* (iszero(S - Diagonal(S)) ? Matrix(Diagonal(randn(rng, size(S, 1)))) :
                    randn(rng, size(S))); C * S * C') for S in f.Σ]
            model === :latent_unique && continue             # it would leave the model
            model in (:dep_common, :mean_design) && (Σ[2] = f.Σ[2] .* exp(0.04randn(rng)))
            @test -_rt_dense(Y, parts(Σ), f.sigma_eps * exp(0.02randn(rng)), row)[1] <= f.reml_loglik + 1e-8
        end
    end

    @testset "standard errors from a dense Hessian" begin
        rng = StableRNG(21)
        Y, x = _rt_coefs(rng; p = 10)
        n = 25
        f = fit_gaussian_column_coef(Y, x, _rt_full; fixed = [ones(n) x], reml = true)
        θ = [f.Σ[1][1, 1], f.Σ[1][2, 1], f.Σ[1][2, 2], f.sigma_eps]
        H = ForwardDiff.hessian(θ) do u
            _rt_dense(Y, [([u[1] u[2]; u[2] u[3]], (t, i) -> t, (t, i) -> [1.0, x[i]])], u[4],
                (t, i) -> [1.0, x[i]])[1]
        end
        @test [f.se_Σ[1][1, 1], f.se_Σ[1][2, 1], f.se_Σ[1][2, 2]] ≈ sqrt.(diag(inv(H)))[1:3] rtol = 1e-5

        Y, g, x = _rt_slopes(rng; p = 2, L = 20)
        n = length(g)
        f = fit_per_trait_random_slope_gaussian(Y, g, [ones(n) x]; reml = true, trait_names = ["a", "b"])
        @test f.status === :interior
        u = [log.(sqrt.(f.ψ²[1])); log.(sqrt.(f.ψ²[2])); log(f.sigma_eps)]
        H = ForwardDiff.hessian(u) do v
            _rt_dense(Y, [(Matrix(Diagonal(exp.(2 .* v[(2k - 1):(2k)]))), (t, i) -> g[i],
                (t, i) -> (k == 1 ? 1.0 : x[i]) .* _rt_unit(t, 2)) for k in 1:2], exp(v[5]),
                (t, i) -> _rt_unit(t, 2))[1]
        end
        se = sqrt.(diag(inv(H)))
        ci = slope_sd_ci(f)
        @test [(r.trait, r.term) for r in ci] ==
              [("a", "intercept"), ("a", "slope"), ("b", "intercept"), ("b", "slope")]
        @test [r.se_transformed for r in ci] ≈ se[[1, 3, 2, 4]] rtol = 1e-5
        @test [r.estimate for r in ci] ≈ exp.(u[[1, 3, 2, 4]])
        @test [r.lower for r in ci] ≈ exp.(u[[1, 3, 2, 4]] .- 1.959963984540054 .* se[[1, 3, 2, 4]]) rtol = 1e-5
        logs = slope_sd_ci(f; scale = :log, level = 0.9)
        @test exp.([r.estimate for r in logs]) ≈ [r.estimate for r in ci]
        half = 1.6448536269514722 .* se[[1, 3, 2, 4]]
        @test [r.lower for r in logs] ≈ u[[1, 3, 2, 4]] .- half rtol = 1e-5
        @test [r.upper for r in logs] ≈ u[[1, 3, 2, 4]] .+ half rtol = 1e-5
        @test dof(f) == 2 + 4 + 1
        @test keys(ci[1]) == keys(slope_sd_ci(fit_per_trait_random_slope_gaussian(Y, g, [ones(n) x]))[1])

        Y, unit, cl = _rt_groups(rng; p = 2)
        f = _rt_quiet(() -> fit_gllvm(Y; unit, cluster = cl, reml = true, grouping =
            [GroupingTerm(:unit; mode = :dep), GroupingTerm(:cluster; mode = :indep, common = true)]))
        if f.status === :interior
            θ = [f.Σ[1][1, 1], f.Σ[1][2, 1], f.Σ[1][2, 2], f.Σ[2][1, 1], f.sigma_eps]
            H = ForwardDiff.hessian(θ) do u
                _rt_dense(Y, [([u[1] u[2]; u[2] u[3]], (t, i) -> unit[i], (t, i) -> _rt_unit(t, 2)),
                    ([u[4] 0; 0 u[4]], (t, i) -> cl[i], (t, i) -> _rt_unit(t, 2))], u[5],
                    (t, i) -> _rt_unit(t, 2))[1]
            end
            s = sqrt.(diag(inv(H)))
            @test [f.se_Σ[1][1, 1], f.se_Σ[1][2, 1], f.se_Σ[1][2, 2]] ≈ s[1:3] rtol = 1e-5
            @test diag(f.se_Σ[2]) ≈ fill(s[4], 2) rtol = 1e-5
        end
        @test f.status === :interior
    end

    @testset "the same model through two fitters" begin
        Y, unit, cl = _rt_groups(StableRNG(5))
        f = _rt_quiet(() -> fit_gllvm(Y; grouping = [GroupingTerm(:unit; rank = 1, unique = true)], unit, reml = true))
        g = _rt_quiet(() -> fit_latent_unique_unit_gaussian(Y, unit; K = 1, reml = true))
        @test f.reml_loglik ≈ g.reml_loglik atol = 1e-7
        @test f.Σ[1] ≈ g.Σ_B rtol = 1e-4
        @test dof(f) == dof(g)
        @test f.se_Σ[1] ≈ g.se_Σ_B rtol = 1e-3
        a = _rt_quiet(() -> fit_per_trait_random_slope_gaussian(Y, unit, ones(48, 1); reml = true))
        b = _rt_quiet(() -> fit_indep_gllvm(Y, unit; reml = true))
        @test a.reml_loglik ≈ b.reml_loglik atol = 1e-8
        @test a.se_Σ[1][1, 1] ≈ b.se_Σ_B[1, 1] rtol = 1e-6
        # the formula route
        data = (; site = unit, block = cl, z = randn(StableRNG(6), 48))
        h = _rt_quiet(() -> gllvm(StatsModels.@formula(y ~ 1), Y, data; grouping = _RT_CLUSTER,
            unit = :site, cluster = :block, reml = true))
        k = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit, cluster = cl, reml = true))
        @test h.reml_loglik ≈ k.reml_loglik atol = 1e-8
        # labels are only labels
        m = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit = string.("u", unit), cluster = 100 .- cl, reml = true))
        @test m.reml_loglik ≈ k.reml_loglik atol = 1e-8
    end

    @testset "origin and units" begin
        Y, x = _rt_coefs(StableRNG(31))
        fit(z, term = _rt_full) = _rt_quiet(() -> fit_gaussian_column_coef(Y, z, term; reml = true))
        a = fit(x)
        for (c, s) in ((1.0, 2000.0), (1e-6, 0.0), (1e5, 0.0))
            b = fit(c .* x .+ s)
            T = [1 -s / c; 0 1 / c]
            @test b.reml_loglik ≈ a.reml_loglik atol = 1e-6
            @test b.Σ[1] ≈ T * a.Σ[1] * T' rtol = 1e-4
        end
        a, b = fit(x, _rt_diag), fit(1e4 .* x, _rt_diag)
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-6
        @test b.Σ[1][2, 2] * 1e8 ≈ a.Σ[1][2, 2] rtol = 1e-4
        Y, g, x = _rt_slopes(StableRNG(32))
        Z = [ones(length(g)) x]
        slope(Y, X = nothing) = _rt_quiet(() -> fit_per_trait_random_slope_gaussian(Y, g, Z; X, reml = true))
        a, b = slope(Y), slope(1e5 .* Y)
        @test b.Σ[2] ≈ 1e10 .* a.Σ[2] rtol = 1e-5
        a, b = slope(Y, reshape(x, :, 1)), slope(Y, reshape(x .+ 2000, :, 1))
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-6
        @test coef(b)[1:3] .+ 2000 .* coef(b)[4:6] ≈ coef(a)[1:3] atol = 1e-6
        @test stderror(b)[4:6] ≈ stderror(a)[4:6] rtol = 1e-6
    end

    @testset "variances at zero are named" begin
        rng = StableRNG(41)
        n, unit = 60, repeat(1:15; inner = 4)
        Y = randn(rng, 3, n)
        Y .-= reduce(hcat, [mean(Y[:, unit .== g]; dims = 2) for g in unit])   # equal unit means
        f = @test_logs (:warn, r"variance at zero") fit_gllvm(Y; reml = true, unit,
            grouping = [GroupingTerm(:unit; mode = :indep)])
        @test f.status === :boundary && !f.converged
        @test f.boundary == ["ψ²[unit] at trait$t" for t in 1:3]
        @test iszero(f.Σ[1]) && all(isnan, f.se_Σ[1])
        @test all(isfinite, stderror(f))
        @test occursin("BOUNDARY", sprint(show, f))
        f = _rt_quiet(() -> fit_gllvm(Y; reml = true, unit, grouping = [GroupingTerm(:unit; mode = :indep, common = true)]))
        @test f.boundary == ["ψ²[unit]"]
        f = _rt_quiet(() -> fit_gllvm(Y; reml = true, unit, grouping = [GroupingTerm(:unit; mode = :dep)]))
        @test first(f.boundary) == "Σ[unit] (rank 0 of 3)"
        f = _rt_quiet(() -> fit_gllvm(Y; reml = true, unit, grouping = [GroupingTerm(:unit; rank = 1)]))
        @test f.boundary == ["Λ[unit] (rank 0 of 1)"]
        # one trait at zero: the others keep their standard errors
        A = Y .+ [1, 1, 0] .* randn(rng, 3, 15)[:, unit]
        f = _rt_quiet(() -> fit_gllvm(A; reml = true, unit, grouping = [GroupingTerm(:unit; mode = :indep)]))
        @test f.boundary == ["ψ²[unit] at trait3"]
        @test isnan.(diag(f.se_Σ[1])) == [false, false, true]
        A[2, :] .= Y[2, :]                              # and now only trait 1 varies
        f = _rt_quiet(() -> fit_gllvm(A; reml = true, unit, grouping = [GroupingTerm(:unit; mode = :dep)]))
        @test f.boundary == ["Σ[unit] (rank 1 of 3)", "Σ[unit] at trait2", "Σ[unit] at trait3"]
        f = _rt_quiet(() -> fit_per_trait_random_slope_gaussian(Y, unit, ones(n, 1); reml = true))
        ci = slope_sd_ci(f)
        @test all(r -> r.method === :failed && r.estimate == 0 && isnan(r.upper), ci)
    end

    @testset "extra starts" begin
        # Without the extra starts these two fits stop at a poorer maximum.
        Y, unit, cl = _rt_groups(StableRNG(52))
        f = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit, cluster = cl, reml = true))
        @test f.reml_loglik >= -154.92702 - 1e-4
        Y, g, x = _rt_slopes(StableRNG(94); p = 3, L = 6, m = 2)
        f = _rt_quiet(() -> fit_per_trait_random_slope_gaussian(Y, g, [ones(12) x]; reml = true))
        @test f.reml_loglik >= -37.39690 - 1e-4
    end

    @testset "groups and traits without data" begin
        Y, unit, cl = _rt_groups(StableRNG(81))
        A = Matrix{Union{Missing, Float64}}(Y); A[:, unit .== 3] .= missing
        fit(Y, unit, cl) = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit, cluster = cl, reml = true))
        f, g = fit(A, unit, cl), fit(Y[:, unit .!= 3], unit[unit .!= 3], cl[unit .!= 3])
        @test f.n_levels == g.n_levels && f.n_levels[1] == 11
        @test f.reml_loglik ≈ g.reml_loglik atol = 1e-8
        W, x = _rt_coefs(StableRNG(82))
        A = Matrix{Union{Missing, Float64}}(W); A[2, :] .= missing
        f, g = [_rt_quiet(() -> fit_gaussian_column_coef(R, x, _rt_full; fixed = [ones(25) x], reml = true))
                for R in (A, W[[1; 3:8], :])]
        @test f.reml_loglik ≈ g.reml_loglik atol = 1e-8
        @test f.Σ[1] ≈ g.Σ[1] rtol = 1e-6
        @test f.n_levels == [7]
        @test_throws "REML needs at least 2" fit_gaussian_column_coef(fill(missing, 8, 25), x, _rt_full; reml = true)
        A = Matrix{Union{Missing, Float64}}(Y); A[2, :] .= missing
        @test_throws "has no observed cell" fit(A, unit, cl)
    end

    @testset "exact data have no usable fit" begin
        Y, x = _rt_coefs(StableRNG(51))
        B = randn(StableRNG(52), 8, 2)
        f = @test_logs (:warn, r"Do not use the estimates") match_mode = :any fit_gaussian_column_coef(
            B * [ones(25) x]', x, _rt_full; reml = true)
        @test f.status in (:no_maximum, :failed) && !f.converged
    end

    @testset "reading a fit" begin
        Y, unit, cl = _rt_groups(StableRNG(61))
        f = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit, cluster = cl, reml = true))
        S = extract_Sigma(f; level = :unit)
        @test S.Sigma == f.Σ[1] && diag(S.R) ≈ ones(3)
        @test extract_Sigma(f; level = :unit, part = :shared).Sigma +
              Diagonal(extract_Sigma(f; level = :unit, part = :unique).s) ≈ S.Sigma
        @test iszero(extract_Sigma(f; level = :cluster, part = :shared).Sigma)
        @test extract_Sigma(f; level = :residual).Sigma ≈ f.sigma_eps^2 * I
        @test_throws "none was given" extract_Sigma(f)
        @test_throws "do not support GaussianREMLTermsFit" getLoadings(f)
        @test_throws "do not support GaussianREMLTermsFit" check_gllvmTMB(f)
        @test_throws "level must be one of" extract_Sigma(f; level = :phy)
        @test_throws "part must be" extract_Sigma(f; level = :unit, part = :all)
        @test f.Λ[1][1, 1] > 0
        @test f.n_levels == [12, length(unique(cl))]
        @test loglikelihood(f) == f.reml_loglik
        @test dof(f) == 3 + 3 + 3 + 3 + 1
        @test size(confint(f)) == (3, 2)
        @test (@test_logs (:warn, r"restricted likelihood") match_mode = :any aic(f)) ≈ 2dof(f) - 2f.reml_loglik
        @test bic(f) ≈ log(nobs(f)) * dof(f) - 2f.reml_loglik
        @test_throws "reml = false" GLLVModels.gllvm_anova(f, f)
        @test_throws "is not available for a REML fit" grouped_gaussian_intervals(Y, f; unit, cluster = cl)
        @test_throws "slope_sd_ci needs" slope_sd_ci(f)
        @test_throws "column_coef needs" column_coef(f)
        d = _rt_quiet(() -> fit_gllvm(Y; grouping = [GroupingTerm(:unit; mode = :dep)], unit, reml = true))
        @test isempty(d.Λ[1])
        @test extract_Sigma(d; level = :unit, part = :shared).Sigma == d.Σ[1]
        @test iszero(extract_Sigma(d; level = :unit, part = :unique).s)
        # as many loadings as traits: the same covariance, and the loadings are kept
        l = _rt_quiet(() -> fit_gllvm(Y; grouping = [GroupingTerm(:unit; rank = 3)], unit, reml = true))
        @test l.reml_loglik ≈ d.reml_loglik atol = 1e-6
        @test size(l.Λ[1]) == (3, 3) && extract_Sigma(l; level = :unit, part = :shared).Sigma ≈ l.Σ[1]
        X = [Float64(t == s) for t in 1:3, i in 1:48, s in 1:3]
        f = _rt_quiet(() -> fit_gllvm(Y; grouping = _RT_CLUSTER, unit, cluster = cl, reml = true, X,
            coefficient_names = ["a", "b", "c"]))
        @test StatsModels.coefnames(f) == ["a", "b", "c"]

        Y, x = _rt_coefs(StableRNG(62))
        f = fit_gaussian_column_coef(Y, x, _rt_full; fixed = [ones(25) x], fixed_names = ["one", "x"], reml = true)
        t = column_coef(f)
        @test t.term == ["one", "x"] && t.Estimate == coef(f) && t.StdErr ≈ stderror(f)
        S = extract_Sigma(f)
        @test S.Sigma == f.Σ[1] && S.part === :dep && S.basis == ["(Intercept)", "x"]
        @test extract_Sigma(f; part = :dep) == S
        @test_throws "fitted bar" extract_Sigma(f; part = :indep)
        @test_throws "the one level" extract_Sigma(f; level = :unit)
        @test dof(f) == 2 + 3 + 1
        d = _rt_quiet(() -> fit_gaussian_column_coef(Y, x, _rt_diag; reml = true))
        @test extract_Sigma(d).part === :indep && dof(d) == 1 + 2 + 1
        @test f.row_names == [["(Intercept)", "x"]]
    end

    @testset "arguments" begin
        Y, unit, cl = _rt_groups(StableRNG(71))
        n = 48
        g = [GroupingTerm(:unit; mode = :indep)]
        grouped(; kw...) = fit_gllvm(Y; grouping = g, unit, kw...)
        @test_throws "needs reml = true" grouped(algorithm = :ai_reml)
        @test_throws "algorithm must be" grouped(reml = true, algorithm = :newton)
        @test_throws "g_tol is not used" grouped(reml = true, g_tol = 1e-3)
        @test_throws "start is not used" grouped(reml = true, start = zeros(7))
        @test_throws "iterations must be" grouped(reml = true, iterations = 0)
        @test_throws "no mean coefficients" grouped(reml = true, X = zeros(3n, 0))
        @test_throws "more than the 3 traits" fit_gllvm(Y; grouping = [GroupingTerm(:unit; rank = 4)], unit, reml = true)
        @test_throws "REML needs at least 2" fit_gllvm(Y; grouping = g, unit = ones(Int, n), reml = true)
        @test_throws "cannot estimate every variance" fit_gllvm(Y; grouping = g, unit = 1:n, reml = true)
        @test grouped(reml = false) isa GroupedGaussianFit
        @test_throws "missing responses are not supported" fit_gllvm(_rt_holes(StableRNG(1), Y); grouping = g, unit)
        # REML stays closed where the model is not exactly Gaussian, or has another fitter
        C = [rand(StableRNG(i), Poisson(2.0)) for i in reshape(1:3n, 3, n)]
        @test_throws "reml = true is not available" fit_gllvm(C; family = Poisson(), grouping = g, unit, reml = true)
        @test_throws "reml = true is not available" fit_gllvm(Y; K = 1, reml = true)
        tree = sparse(1.0I, 3, 3)
        @test_throws "phylo must be a PrecisionPhy" fit_gllvm(Y; grouping = g, unit, phylo = tree, reml = true)
        @test_throws "reml = true is not available" gllvm(StatsModels.@formula(y ~ 1), Y, (; z = randn(n)); K = 1, reml = true)
        # a mask leaves cells out in the same way as `missing`
        M = trues(3, n); M[2, 5] = false
        Ym = Matrix{Union{Missing, Float64}}(Y); Ym[2, 5] = missing
        @test _rt_quiet(() -> grouped(reml = true, mask = M)).reml_loglik ≈
              _rt_quiet(() -> fit_gllvm(Ym; grouping = g, unit, reml = true)).reml_loglik

        Z = [ones(n) randn(StableRNG(2), n)]
        slope(; Z = Z, kw...) = fit_per_trait_random_slope_gaussian(Y, unit, Z; reml = true, kw...)
        @test_throws "g_tol is not used" slope(g_tol = 1e-3)
        @test_throws "different names" slope(terms = ["a", "a"])
        @test_throws "cannot estimate every variance" slope(Z = [ones(n) ones(n)])
        @test_throws "intercept plus X has rank 1" slope(X = ones(n, 1))
        @test_throws "needs reml = true" fit_per_trait_random_slope_gaussian(Y, unit, Z; algorithm = :lbfgs)
        W, x = _rt_coefs(StableRNG(72))
        coefs(; W = W, kw...) = fit_gaussian_column_coef(W, x, _rt_full; reml = true, kw...)
        @test_throws "g_tol is not used" coefs(g_tol = 1e-3)
        # one step is not enough, and is not called a fit
        for f in _rt_quiet(() -> (grouped(reml = true, iterations = 1), slope(iterations = 1), coefs(iterations = 1)))
            @test f.status === :failed && !f.converged
        end
        @test_throws "no mean coefficients" coefs(fixed = zeros(25, 0))
        @test_throws "REML needs at least 2" coefs(W = W[1:1, :])
        @test_throws "missing" fit_gaussian_column_coef(_rt_holes(StableRNG(3), W), x, _rt_full)
        term0 = column_coef(:(1 | trait))
        @test _rt_quiet(() -> fit_gaussian_column_coef(W, term0; reml = true)) isa GaussianREMLTermsFit
    end
end
