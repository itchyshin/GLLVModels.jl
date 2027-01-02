# `reml = true` in the Gaussian fitters with several variance components, against gllvmTMB's
# REML fits, closed forms for balanced data, and dense formulas that share no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_models.jl
using Test, GLLVModels, LinearAlgebra
using JSON3, StableRNGs, Statistics
const coefnames = GLLVModels.StatsAPI.coefnames
using Logging: with_logger, NullLogger
using Distributions: Poisson

isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

_rm_quiet(f) = with_logger(f, NullLogger())

function _rm_data(rng; p = 4, L = 25, m = 3, K = 1, missing_rate = 0.0)
    n = L * m
    unit = repeat(1:L; inner = m)
    between = randn(rng, p, K) * randn(rng, K, L) .+ 0.6 .* randn(rng, p, L)
    Y = between[:, unit] .+ 0.5 .* randn(rng, p, 1) * randn(rng, 1, n) .+
        0.5 .* randn(rng, p, n) .+ (1:p)
    missing_rate == 0 && return Y, unit
    return [rand(rng) < missing_rate ? missing : v for v in Y], unit
end
# Balanced data whose within-unit REML covariance is exactly C.
function _rm_within(rng, C; L = 30, m = 4)
    p = size(C, 1)
    unit = repeat(1:L; inner = m)
    E = randn(rng, p, L * m)
    for g in 1:L
        E[:, unit .== g] .-= mean(E[:, unit .== g]; dims = 2)
    end
    E = cholesky(Symmetric(C)).L * (cholesky(Symmetric(E * E' ./ (L * (m - 1)))).L \ E)
    Z = randn(rng, p, L)
    Z .-= mean(Z; dims = 2)
    Z = cholesky(Symmetric(cov(Z; dims = 2))).L \ Z
    b = fill(1.5, p)
    return (cholesky(Symmetric(b * b' + I + C ./ m)).L * Z)[:, unit] .+ E, unit
end
_rm_fit(m, Y, u; kw...) = _rm_quiet() do
    m === :pervar ? fit_gaussian_pervar_gllvm(Y; K = 1, reml = true, kw...) :
    m === :latent_unique ? fit_latent_unique_unit_gaussian(Y, u; K = 1, reml = true, kw...) :
    m === :dep ? fit_dep_gllvm(Y, u; reml = true, kw...) :
    m === :indep ? fit_indep_gllvm(Y, u; reml = true, kw...) :
    fit_twolevel_gaussian(Y, u; K_B = 1, K_W = 1, reml = true, kw...)
end
const _RM_MODELS = (:pervar, :latent_unique, :dep, :indep, :twolevel)

# Dense -log restricted likelihood of the observed cells at covariances Σ_B (same unit, or same
# column for :pervar) and Σ_W (same column), with the GLS means.
function _rm_dense(Σ_B, Σ_W, Y, level, X = nothing)
    p, n = size(Y)
    cells = [(t, i) for i in 1:n for t in 1:p if !ismissing(Y[t, i])]
    V = [(level[a[2]] == level[b[2]]) * Σ_B[a[1], b[1]] + (a[2] == b[2]) * Σ_W[a[1], b[1]]
         for a in cells, b in cells]
    q = X === nothing ? 0 : size(X, 2)
    D = [k == 0 ? Float64(t == s) : (t == s) * X[i, k] for (t, i) in cells, s in 1:p, k in 0:q]
    D = reshape(D, length(cells), :)
    y = [Float64(Y[c...]) for c in cells]
    F = cholesky(Symmetric(V))
    G = cholesky(Symmetric(D' * (F \ D)))
    β = G \ (D' * (F \ y))
    r = y - D * β
    N, k = size(D)
    return ((N - k) * log(2π) + logdet(F) + logdet(G) + dot(r, F \ r)) / 2, β, inv(G)
end

@testset "Gaussian fitters with reml = true" begin
    @testset "agree with gllvmTMB's REML fits" begin
        J = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_models.json"), String))
        mat(rows) = reduce(hcat, [Float64.(r) for r in rows])
        for (key, r) in J.fits
            model, name = split(String(key), "__")
            d = J.data[Symbol(name)]
            obs = indexin(d.obs, unique(d.obs))
            Y = Matrix{Union{Missing, Float64}}(missing, maximum(d.trait), maximum(obs))
            unit = zeros(Int, size(Y, 2))
            for i in eachindex(obs)
                unit[obs[i]] = d.unit[i]
                d.value[i] === nothing || (Y[d.trait[i], obs[i]] = d.value[i])
            end
            p, n = size(Y)
            Σ = mat(r.Sigma_unit)
            @testset "$key" begin
                if model == "latent_shared"
                    X = [Float64(t == s) for t in 1:p, _ in 1:n, s in 1:p]
                    f = _rm_quiet(() -> fit_gaussian_gllvm(Y; K = 2, X, reml = true))
                    @test f isa GaussianREMLFit
                    @test f.converged
                    @test f.σ_eps ≈ r.sigma_eps rtol = 1e-6
                    S = f.Λ * f.Λ'
                else
                    # gllvmTMB holds a small residual SD fixed when each cell has its own variance
                    s = Float64(r.sigma_eps)
                    f = _rm_quiet() do
                        model == "latent_unique_onerow" ?
                            fit_gaussian_pervar_gllvm(Y; K = 2, fixed_residual_sd = s, reml = true) :
                        model == "latent_unique_rep" ?
                            fit_latent_unique_unit_gaussian(Y, unit; K = 2, reml = true) :
                        model == "indep_rep" ? fit_indep_gllvm(Y, unit; reml = true) :
                        model == "dep_rep" ? fit_dep_gllvm(Y, unit; reml = true) :
                        fit_twolevel_gaussian(Y, unit; K_B = 2, K_W = 1, reml = true)
                    end
                    @test f.status in (:interior, :boundary)
                    @test nobs(f) == r.N_observed
                    S = f.Σ_B
                    model == "latent_unique_onerow" && (Σ += s^2 * I)
                    model == "two_level" && @test f.Σ_W ≈ mat(r.Sigma_unit_obs) + s^2 * I atol = 1e-5
                end
                @test f.reml_loglik ≈ r.logLik atol = 1e-6
                @test S ≈ Σ atol = 2e-5
                @test f.β ≈ Float64.(r.beta) atol = 1e-5
            end
        end
    end

    @testset "balanced data: the ANOVA estimates" begin
        Y, u = _rm_data(StableRNG(3); p = 3, L = 40, m = 4)
        p, L, m = 3, 40, 4
        means = reduce(hcat, [mean(Y[:, u .== g]; dims = 2) for g in 1:L])
        within = Y .- means[:, u]
        MSW = sum(abs2, within) / (p * L * (m - 1))
        B = m .* cov(means; dims = 2)
        f = _rm_fit(:dep, Y, u)
        @test f.status === :interior
        @test f.Σ_B ≈ (B - MSW * I) ./ m rtol = 1e-6
        @test f.Σ_W ≈ MSW * I rtol = 1e-7
        g = _rm_fit(:indep, Y, u)
        @test g.Σ_B ≈ Diagonal((diag(B) .- MSW) ./ m) rtol = 1e-6
        # standard errors of the ANOVA estimates
        v = 2 * MSW^2 / (p * L * (m - 1))
        @test diag(g.se_Σ_B) ≈ [sqrt(2 * b^2 / (L - 1) + v) / m for b in diag(B)] rtol = 1e-4
        @test diag(g.se_Σ_W) ≈ fill(sqrt(v), p) rtol = 1e-4
        @test isnan(g.se_Σ_B[1, 2])
        @test repeatability(f) ≈ diag(f.Σ_B) ./ (diag(f.Σ_B) .+ MSW)
    end

    @testset "dense value, means and maximum: $m, missing = $miss" for m in _RM_MODELS,
            miss in (0.0, 0.15)
        rng = StableRNG(20 + round(Int, 100miss))
        Y, u = _rm_data(rng; L = 14, missing_rate = miss)
        n = size(Y, 2)
        X = m in (:latent_unique, :dep, :indep) ? randn(rng, n, 2) .+ 5 : nothing
        f = _rm_fit(m, Y, u; (X === nothing ? (;) : (; X))...)
        @test f isa GaussianREMLModelFit
        @test f.model === m
        @test f.status in (:interior, :boundary)
        level = m === :pervar ? collect(1:n) : u
        value, β, C = _rm_dense(f.Σ_B, f.Σ_W, Y, level, X)
        @test -f.reml_loglik ≈ value rtol = 1e-9
        @test coef(f) ≈ β rtol = 1e-7
        @test vcov(f) ≈ C rtol = 1e-6
        @test stderror(f) ≈ sqrt.(diag(C)) rtol = 1e-6
        @test length(coefnames(f)) == length(β)
        # no nearby parameters of the same model do better
        for _ in 1:12, h in (1e-3, 1e-2)
            move(A) = A .* (1 .+ h .* randn(rng, size(A)...))
            Λ_B, Λ_W = move(f.Λ_B), move(f.Λ_W)
            ψ_B, ψ_W = move(f.ψ²_B), move(f.ψ²_W)
            Σ_B = m === :dep ? (R = cholesky(Symmetric(f.Σ_B + 1e-9I)).L; A = move(Matrix(R)); A * A') :
                  Λ_B * Λ_B' + Diagonal(ψ_B)
            m in (:latent_unique, :dep, :indep) && (ψ_W .= ψ_W[1])
            @test _rm_dense(Σ_B, Λ_W * Λ_W' + Diagonal(ψ_W), Y, level, X)[1] >= value - 1e-7
        end
        g = _rm_fit(m, Y, u; algorithm = :lbfgs, (X === nothing ? (;) : (; X))...)
        @test g.algorithm === :lbfgs
        @test g.reml_loglik ≈ f.reml_loglik atol = 1e-5
        @test f.algorithm === :ai_reml || f.fallback_used
    end

    @testset "standard errors of Σ from a dense Hessian" begin
        rng = StableRNG(5)
        Y = [1.0, 0.8, 0.7] * randn(rng, 1, 150) .+ 0.6 .* randn(rng, 3, 150)
        f = _rm_fit(:pervar, Y, nothing)
        @test f.status === :interior
        θ = [f.Λ_B[:, 1]; log.(f.ψ²_B)]
        Σ_of(θ) = θ[1:3] * θ[1:3]' + Diagonal(exp.(θ[4:6]))
        F(θ) = _rm_dense(Σ_of(θ), zeros(3, 3), Y, 1:150)[1]
        h = 1e-3
        e(i) = [Float64(j == i) for j in 1:6] .* h
        H = [(F(θ + e(i) + e(j)) - F(θ + e(i) - e(j)) - F(θ - e(i) + e(j)) + F(θ - e(i) - e(j))) / 4h^2
             for i in 1:6, j in 1:6]
        A = reduce(hcat, [vec(Σ_of(θ + e(i)) - Σ_of(θ - e(i))) ./ 2h for i in 1:6])
        @test vec(f.se_Σ_B) ≈ sqrt.(diag(A * inv(H) * A')) rtol = 1e-3
        @test all(==(0), f.Σ_W)
        @test all(isnan, f.se_Σ_W)
    end

    @testset "units of the traits and names of the units do not matter" begin
        Y, u = _rm_data(StableRNG(8))
        c = [1e4, 1.0, 1e-3, 20.0]
        for m in (:pervar, :twolevel)
            f, g = _rm_fit(m, Y, u), _rm_fit(m, c .* Y, ["id$(100 - k)" for k in u])
            @test g.Σ_B ≈ c .* f.Σ_B .* c' rtol = 1e-5
            @test g.Σ_W ≈ c .* f.Σ_W .* c' rtol = 1e-5
            @test g.reml_loglik ≈ f.reml_loglik - (size(Y, 2) - 1) * sum(log, c) atol = 1e-5
        end
        # a covariate's origin moves only the intercepts
        x = randn(StableRNG(1), size(Y, 2))
        f, g = _rm_fit(:indep, Y, u; X = x), _rm_fit(:indep, Y, u; X = x .+ 1000)
        @test g.reml_loglik ≈ f.reml_loglik atol = 1e-6
        @test coef(g)[5:8] ≈ coef(f)[5:8] rtol = 1e-7
        @test coef(g)[1:4] ≈ coef(f)[1:4] .- 1000 .* coef(f)[5:8] rtol = 1e-6
    end

    @testset "a variance at zero is reported" begin
        rng = StableRNG(11)
        L, m = 30, 3
        u = repeat(1:L; inner = m)
        Y = randn(rng, 3, L * m)
        for t in 1:3, g in 1:L                              # unit means closer than chance
            Y[t, u .== g] .-= mean(Y[t, u .== g])
        end
        f = @test_logs (:warn, r"variance at zero.*ψ²_B\[1\]") match_mode = :any fit_indep_gllvm(
            Y, u; reml = true)
        @test f.status === :boundary
        @test !f.converged
        @test f.boundary == ["ψ²_B[1]", "ψ²_B[2]", "ψ²_B[3]"]
        @test all(==(0), f.Σ_B)
        @test all(isfinite, diag(f.se_Σ_W))
        @test occursin("BOUNDARY", sprint(show, f))
        g = _rm_fit(:dep, Y, u)
        @test g.boundary == ["Σ_B (rank 0 of 3)"; ["Σ_B[$t,$t]" for t in 1:3]]
        Z = copy(Y)
        Z[[1, 3], :] .+= 2 .* randn(rng, 2, L)[:, u]        # only trait 2 has no unit variance
        @test "Σ_B[2,2]" in _rm_fit(:dep, Z, u).boundary
        @test _rm_fit(:indep, Z, u).boundary == ["ψ²_B[2]"]
        @test summary(g) == sprint(show, g)
        # within units, trait 2 varies only with the shared factor
        rng2 = StableRNG(31)
        v = repeat(1:30; inner = 4)
        T = randn(rng2, 4, 30)[:, v] .+ [0.8, 1.0, 0.7, 0.6] * randn(rng2, 1, 120) .+
            [0.5, 0, 0.5, 0.5] .* randn(rng2, 4, 120)
        @test _rm_fit(:twolevel, T, v).boundary == ["ψ²_W[2]"]
        @test _rm_fit(:twolevel, _rm_within(StableRNG(1), Matrix(1.0I, 3, 3))...).boundary ==
              ["Λ_W (rank 0 of 1)"]
        a = [0.8, 0.7, 0.6, 0]
        @test _rm_fit(:twolevel, _rm_within(StableRNG(1), a * a' + 0.5I)...).boundary == ["Λ_W[4,:]"]
        h = _rm_fit(:pervar, Y, u; fixed_residual_sd = 0.99)
        @test h.boundary[(end - 2):end] == ["ψ²_B[$t] (beyond fixed_residual_sd²)" for t in 1:3]
        @test h.ψ²_B ≈ fill(0.99^2, 3) rtol = 1e-6
    end

    @testset "the better of several maxima" begin
        for (seed, best) in ((9, -111.93107), (11, -125.74066))         # one start: 0.5 and 1.4 lower
            rng = StableRNG(seed)
            u = repeat(1:10; inner = 2)
            Y = (randn(rng, 5, 2) * randn(rng, 2, 10) .+ 0.6 .* randn(rng, 5, 10))[:, u] .+
                0.5 .* randn(rng, 5, 20)
            f = _rm_quiet(() -> fit_twolevel_gaussian(Y, u; K_B = 2, K_W = 1, reml = true))
            @test f.reml_loglik >= best - 1e-4
        end
    end

    @testset "signs of the loadings, and the search that was asked for" begin
        Y, u = _rm_data(StableRNG(6); L = 14)               # the search itself ends at negative signs
        for m in (:pervar, :latent_unique, :twolevel)
            f = _rm_fit(m, Y, u)
            @test f.Λ_B[1, 1] > 0
            m === :twolevel && @test f.Λ_W[1, 1] > 0
        end
        Y, u = _rm_data(StableRNG(8); L = 14)
        for m in (:dep, :indep)
            @test _rm_fit(m, Y, u; algorithm = :lbfgs).iterations > _rm_fit(m, Y, u).iterations
        end
    end

    @testset "summaries" begin
        Y, u = _rm_data(StableRNG(12); L = 40)
        f = _rm_fit(:twolevel, Y, u)
        @test loglikelihood(f) == f.reml_loglik
        @test dof(f) == 4 + 4 + 4 + 4 + 4
        @test nobs(f) == length(Y)
        @test f.n_units == 40
        @test _rm_fit(:indep, [Y fill(missing, 4)], [u; 99]).n_units == 40
        @test _rm_fit(:pervar, [Y fill(missing, 4)], u).n_units == size(Y, 2)
        ci = confint(f; level = 0.9)
        @test size(ci) == (4, 2)
        @test (ci[:, 1] .+ ci[:, 2]) ./ 2 ≈ coef(f)
        @test_throws ArgumentError confint(f; level = 1.2)
        @test (@test_logs (:warn, r"restricted likelihood") match_mode = :any aic(f)) ≈
              2 * dof(f) - 2 * f.reml_loglik
        @test _rm_quiet(() -> bic(f)) ≈ dof(f) * log(nobs(f)) - 2 * f.reml_loglik
        @test extract_Sigma(f).Sigma ≈ f.Σ_B
        @test extract_Sigma(f; level = :unit_obs).Sigma ≈ f.Σ_W
        @test extract_Sigma(f; part = :shared).Sigma ≈ f.Λ_B * f.Λ_B'
        @test extract_Sigma(f; part = :unique).s ≈ f.ψ²_B
        @test_throws ArgumentError extract_Sigma(f; part = :none)
        @test all(diag(correlation_B(f)) .≈ 1)
        @test all(diag(correlation_W(f)) .≈ 1)
        @test correlation_B(f)[1, 2] ≈ f.Σ_B[1, 2] / sqrt(f.Σ_B[1, 1] * f.Σ_B[2, 2])
        @test correlation_W(f)[1, 2] ≈ f.Σ_W[1, 2] / sqrt(f.Σ_W[1, 1] * f.Σ_W[2, 2])
        @test f.Λ_B[1, 1] > 0
        d = _rm_fit(:dep, Y, u)
        @test size(d.Λ_B) == (4, 0)
        @test isempty(d.ψ²_B)
        @test_throws ArgumentError extract_Sigma(d; part = :shared)
        w = _rm_fit(:pervar, Y, u)
        @test_throws ArgumentError extract_Sigma(w; level = :unit_obs)
        @test_throws ArgumentError repeatability(w)
        ml = _rm_quiet(() -> fit_twolevel_gaussian(Y, u; K_B = 1, K_W = 1))
        @test_throws ArgumentError gllvm_anova(f, f)
        @test_throws ArgumentError gllvm_anova(f, ml)
        # functions that recompute the maximum likelihood do not take a REML fit
        @test_throws MethodError repeatability_ci(f, Y, u)
        # REML variances are larger than ML ones for the same balanced data
        @test tr(_rm_fit(:indep, Y, u).Σ_B) > tr(_rm_quiet(() -> fit_indep_gllvm(Y, u)).Sigma_B)
    end

    @testset "fit_gaussian_gllvm" begin
        Y, _ = _rm_data(StableRNG(13))
        p, n = size(Y)
        X = [Float64(t == s) for t in 1:p, _ in 1:n, s in 1:p]
        f = fit_gaussian_gllvm(Y; K = 1, X, reml = true)
        @test f.reml_loglik ≈ fit_gaussian_reml(Y, X; K = 1).reml_loglik atol = 1e-8
        mask = trues(p, n)
        mask[2, 3] = mask[4, 9] = false
        g = _rm_quiet(() -> fit_gaussian_gllvm(Y; K = 1, X, mask, reml = true))
        h = _rm_quiet(() -> fit_gaussian_gllvm([mask[c] ? Y[c] : missing for c in CartesianIndices(Y)];
            K = 1, X, reml = true, algorithm = :lbfgs))
        @test g.converged && h.converged
        @test g.reml_loglik ≈ h.reml_loglik atol = 1e-7
        @test occursin("AIC", summary(f))
        Ym = [mask[c] ? Y[c] : missing for c in CartesianIndices(Y)]
        @test -g.reml_loglik ≈ _rm_dense(g.Λ * g.Λ' + g.σ_eps^2 * I, zeros(p, p), Ym, 1:n)[1] rtol = 1e-9
        @test_throws "needs a mean design" fit_gaussian_gllvm(Y; K = 1, reml = true)
        # no residual variance: no maximum
        Z = convert(Matrix{Union{Missing, Float64}}, [1, 0.8, 0.5, 0.3] * randn(StableRNG(2), 1, n))
        Z[2, 3] = missing
        @test !_rm_quiet(() -> fit_gaussian_gllvm(Z; K = 1, X, reml = true)).converged
        @test_throws "p × n × q array" fit_gaussian_gllvm(Y; K = 1, X = randn(n), reml = true)
        @test_throws "g_tol is not used" fit_gaussian_gllvm(Y; K = 1, X, mask, g_tol = 1e-3, reml = true)
        @test_throws "needs repeated units" fit_dep_gllvm(Y; reml = true)
        for bad in ((; K_W = 1), (; has_diag = true), (; offset = zeros(p, n)), (; aghq = true),
                (; X_lv = randn(n, 1)), (; lambda_constraint = fill(NaN, p, 1)))
            @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 1, X, reml = true, bad...)
        end
    end

    @testset "arguments" begin
        Y, u = _rm_data(StableRNG(14); L = 12)
        fitters = (
            (; k...) -> fit_gaussian_pervar_gllvm(Y; K = 1, k...),
            (; k...) -> fit_latent_unique_unit_gaussian(Y, u; K = 1, k...),
            (; k...) -> fit_dep_gllvm(Y, u; k...),
            (; k...) -> fit_indep_gllvm(Y, u; k...),
            (; k...) -> fit_twolevel_gaussian(Y, u; K_B = 1, K_W = 1, k...))
        for fit in fitters
            @test_throws "needs reml = true" fit(; algorithm = :ai_reml)
            @test_throws "must be :ai_reml or :lbfgs" fit(; reml = true, algorithm = :em)
            @test_throws "g_tol is not used" fit(; reml = true, g_tol = 1e-3)
        end
        @test_throws ArgumentError fit_gaussian_pervar_gllvm(Y; K = 1, reml = true, weights = ones(size(Y)...))
        @test_throws ArgumentError fit_twolevel_gaussian(Y, u; K_B = 1, K_W = 1, reml = true, center = false)
        @test_throws ArgumentError fit_twolevel_gaussian(Y, u; K_B = 1, K_W = 1, reml = true,
            lambda_constraint = fill(NaN, 4, 1))
        @test_throws ArgumentError fit_twolevel_gaussian(Y, u; K_B = 5, K_W = 1, reml = true)
        for f in (y -> fit_dep_gllvm(y, u; reml = true),
                  y -> fit_twolevel_gaussian(y, u; K_B = 1, K_W = 1, reml = true),
                  y -> fit_latent_unique_unit_gaussian(y, u; reml = true))
            bad = copy(Y)
            bad[1, 2] = Inf
            @test_throws ArgumentError f(bad)
            none = convert(Matrix{Union{Missing, Float64}}, Y)
            none[2, :] .= missing
            @test_throws ArgumentError _rm_quiet(() -> f(none))
        end
        @test_throws ArgumentError fit_twolevel_gaussian(Y, 1:size(Y, 2); K_B = 1, K_W = 1, reml = true)
        @test_throws ArgumentError fit_dep_gllvm(Y, u; reml = true, family = Poisson())
        x = randn(StableRNG(2), size(Y, 2))
        for X in (ones(size(Y, 2)), [x 2x], [x; 1.0], fill(NaN, size(Y, 2)))
            @test_throws ArgumentError fit_indep_gllvm(Y, u; X, reml = true)
        end
        # `iterations` limits every start
        for algorithm in (:ai_reml, :lbfgs)
            f = _rm_fit(:twolevel, Y, u; iterations = 1, algorithm)
            @test f.status === :failed
            @test f.iterations <= 10
            @test all(isnan, f.se_Σ_B)
        end
        # functions that go on to use a maximum likelihood fit say so
        for call in (() -> fit_gllvm(Y; K = 1, reml = true),
                     () -> fit_gllvm(Y; K = 1, pervar = true, reml = true),
                     () -> select_lv(Y; Kmax = 1, reml = true),
                     () -> cv_gllvm(Y; K = 1, reml = true),
                     () -> ridge_path(Y; K = 1, reml = true),
                     () -> fit_animal_dep_gllvm(Y, Matrix(1.0I, 4, 4); reml = true),
                     () -> fit_phylo_dep_gllvm(Y, augmented_phy("((A:1,B:1):1,(C:1,D:1):1);"); reml = true),
                     () -> fit_animal_latent_gllvm(Y, Matrix(1.0I, 4, 4), 1; reml = true),
                     () -> fit_lognormal_gllvm(exp.(Y); K = 1, reml = true))
            @test_throws "reml = true is not available here" call()
        end
    end
end
