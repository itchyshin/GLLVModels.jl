# `reml = true` for Gaussian sources with a known relatedness matrix, against gllvmTMB's REML
# fits and dense formulas that share no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> -e 'using Test, GLLVModels; include(ARGS[1])' test/auto/test_gaussian_reml_sources.jl
using Test, GLLVModels, LinearAlgebra
using ForwardDiff, JSON3, StableRNGs, SparseArrays, Statistics
import StatsModels
using Logging: with_logger, NullLogger

_rs_quiet(f) = with_logger(f, NullLogger())
const _RS = GLLVModels

# Minus the dense restricted log-likelihood, the GLS means and their covariance. `parts` holds
# (S, Σ): S between the columns of Y, Σ between traits. `D` has one row per cell of vec(Y).
function _rs_dense(Y, parts, σ, D = repeat(Matrix(1.0I, size(Y, 1), size(Y, 1)), size(Y, 2)))
    seen = findall(!ismissing, vec(Y))
    V = sum(kron(S, Σ) for (S, Σ) in parts)[seen, seen] + σ^2 * I
    X = D[seen, :]
    y = Float64.(vec(Y)[seen])
    F = cholesky(Symmetric(V))
    G = cholesky(Symmetric(X' * (F \ X)))
    β = G \ (X' * (F \ y))
    r = y - X * β
    N, q = size(X)
    return ((N - q) * log(2π) + logdet(F) + logdet(G) + dot(r, F \ r)) / 2, β, inv(G)
end

# A correlation matrix times SDs.
function _rs_kernel(rng, m)
    A = randn(rng, m, m)
    C = A * A' / m + 0.4I
    s = range(0.7, 1.6; length = m) ./ sqrt.(diag(C))
    return Matrix(Symmetric(C .* (s * s')))
end

function _rs_data(rng; p = 3, m = 10, reps = 3)
    K, K2 = _rs_kernel(rng, m), _rs_kernel(rng, m)
    g = repeat(1:m; inner = reps)
    draw(C) = randn(rng, p, m) * cholesky(Symmetric(C)).U
    Y = ([0.9, -0.6, 0.5, 0.4, 0.7][1:p] * (randn(rng, 1, m) * cholesky(Symmetric(K)).U) .+
         0.5 .* draw(K) .+ 0.5 .* draw(K2))[:, g] .+ 0.6 .* randn(rng, p, m * reps) .+ (1:p)
    return Y, g, K, K2
end

# S between the columns of Y for a source.
_rs_S(s) = s.projection * s.covariance * s.projection'
_rs_parts(f, ss) = [(_rs_S(s), Σ) for (s, Σ) in zip(ss, f.Σ)]

# The engine model of some sources, built directly, without the rotation.
function _rs_engine(Y, ss; unitlevel = false, seen = trues(size(Y)))
    p, n = size(Y)
    cells = findall(vec(seen))
    W = repeat(Matrix(1.0I, p, p), 1, n)[:, cells]
    terms = _RS._REMLTerm[]
    for s in ss
        onehot = !unitlevel && all(r -> count(!iszero, r) == 1 && sum(r) == 1, eachrow(s.projection))
        level = onehot ? [findfirst(!iszero, r) for r in eachrow(s.projection)] : collect(1:n)
        C = onehot ? s.covariance : Matrix(Symmetric(_rs_S(s)))
        level = repeat(level; inner = p)[cells]
        K = s.mode === :dep ? p : s.mode === :latent ? s.rank : 0
        K > 0 && push!(terms, _RS._REMLTerm(string(s.name), level, W; C, K))
        (s.mode === :indep || s.unique) && push!(terms, _RS._REMLTerm("$(s.name) per row",
            level, W; C, shape = s.common ? :common : :diag))
    end
    return _RS._REMLModel(vec(Y)[cells], repeat(Matrix(1.0I, p, p), n)[cells, :], terms)
end

@testset "REML for sources" begin
    R = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_sources.json"), String))
    p, g = R.p, Int.(R.group)
    n, m = length(g), maximum(g)
    Y = reshape(Float64.(R.Y), p, n)
    x = Float64.(R.x)
    # gllvmTMB adds 1e-8 to the diagonal of K.
    K, K2 = (reshape(Float64.(v), m, m) + 1e-8I for v in (R.K, R.K2))
    iid = Matrix(1.0I, m, m)
    S(C, groups = g; kw...) = SourceCovariance(C; groups, kw...)
    models = (
        dep = groups -> [S(K, groups; name = :k, mode = :dep)],
        latent = groups -> [S(K, groups; name = :k)],
        latent_unique = groups -> [S(K, groups; name = :k, unique = true)],
        indep = groups -> [S(K, groups; name = :k, mode = :indep)],
        scalar = groups -> [S(K, groups; name = :k, mode = :indep, common = true)],
        latent_iid = groups -> [S(K, groups; name = :k), S(iid, groups; name = :id, mode = :indep)],
        two_kernels = groups -> [S(K, groups; name = :k), S(K2, groups; name = :e)],
        covariate = groups -> [S(K, groups; name = :k, mode = :dep)],
        empty_levels = groups -> [S(K, groups; name = :k, mode = :dep)],
    )
    Xcov = cat([[Float64(t == s) for t in 1:p, i in 1:n] for s in 1:p]..., [x[i] for t in 1:p, i in 1:n]; dims = 3)

    @testset "gllvmTMB: $name" for name in keys(models)
        r = R.fits[name]
        keep = name === :empty_levels ? findall(<=(10), g) : 1:n
        X = name === :covariate ? Xcov : nothing
        ss = models[name](g[keep])
        f, h = _rs_quiet() do
            Tuple(fit_gaussian_sources(Y[:, keep]; sources = ss, X, reml = true, algorithm = a)
                  for a in (:ai_reml, :lbfgs))
        end
        boundary = name === :latent_unique
        @test f.status === (boundary ? :boundary : :interior)
        @test f.algorithm === :ai_reml && h.algorithm === :lbfgs && !f.fallback_used
        @test f.reml_loglik ≈ r.logLik atol = 1e-6
        @test h.reml_loglik ≈ f.reml_loglik atol = 1e-7
        @test h.status === f.status
        @test coef(f) ≈ Float64.(r.beta) atol = 1e-6
        @test stderror(f) ≈ Float64.(r.beta_se) atol = 1e-6
        @test f.sigma_eps ≈ only(r.report.sigma_eps) atol = 1e-6
        @test nobs(f) == p * length(keep)
        @test dof(f) == length(r.beta) + sum(length, values(r.par))
        @test h.sigma_eps ≈ f.sigma_eps rtol = 1e-5
        for (a, b) in zip(f.Σ, h.Σ)
            @test a ≈ b atol = 1e-5
        end
        mat(v) = reshape(Float64.(v), p, p)
        # AI-REML stops within about 2e-6 of gllvmTMB's polished maximum.
        if name === :two_kernels
            Σ = reshape(Float64.(r.report.Sigma_kernel), p, p, 2)
            @test f.Σ[1] ≈ Σ[:, :, 1] atol = 5e-6
            @test f.Σ[2] ≈ Σ[:, :, 2] atol = 5e-6
        elseif name === :latent_unique
            # gllvmTMB stops with the zero SD near 2e-5.
            @test f.Σ[1] ≈ mat(r.report.Sigma_phy) + mat(r.report.Sigma_phy_diag) atol = 5e-6
            @test f.ψ²[1] ≈ Float64.(r.report.sd_phy_diag) .^ 2 atol = 5e-6
            @test f.boundary == ["ψ²[k] at trait3"]
        else
            @test f.Σ[1] ≈ mat(r.report.Sigma_phy) atol = 5e-6
            name === :latent_iid && @test f.Σ[2] ≈ Diagonal(Float64.(r.report.sd_q) .^ 2) atol = 5e-6
        end
        # the dense restricted value and GLS means at Julia's estimates
        D = name === :covariate ? reshape(Xcov, p * n, p + 1) : repeat(Matrix(1.0I, p, p), length(keep))
        v, β, V = _rs_dense(Y[:, keep], _rs_parts(f, ss), f.sigma_eps, D)
        @test f.reml_loglik ≈ -v atol = 1e-7
        @test coef(f) ≈ β atol = 1e-7
        @test vcov(f) ≈ V rtol = 1e-6
    end

    @testset "standard errors from a dense Hessian" begin
        f = fit_gaussian_sources(Y; sources = models.dep(g), reml = true)
        S1 = _rs_S(models.dep(g)[1])
        sym(θ) = [θ[1] θ[2] θ[3]; θ[2] θ[4] θ[5]; θ[3] θ[5] θ[6]]
        Σ = f.Σ[1]
        θ = [Σ[1, 1], Σ[2, 1], Σ[3, 1], Σ[2, 2], Σ[3, 2], Σ[3, 3], f.sigma_eps]
        H = ForwardDiff.hessian(u -> _rs_dense(Y, [(S1, sym(u))], u[7])[1], θ)
        @test f.se_Σ[1] ≈ sym(sqrt.(diag(inv(H)))) rtol = 1e-5
        # loadings and a second term: the delta method from the loadings and SDs
        ss = models.latent_iid(g)
        f = fit_gaussian_sources(Y; sources = ss, reml = true)
        λ = f.Λ[1][:, 1]
        θ = [λ; sqrt.(f.ψ²[2]); f.sigma_eps]
        H = ForwardDiff.hessian(θ) do u
            _rs_dense(Y, [(_rs_S(ss[1]), u[1:3] * u[1:3]'), (_rs_S(ss[2]), Matrix(Diagonal(u[4:6] .^ 2)))],
                u[7])[1]
        end
        C = inv(H)
        J(i, j) = (e = zeros(7); e[i] += λ[j]; e[j] += λ[i]; e)
        @test f.se_Σ[1] ≈ [sqrt(J(i, j)' * C * J(i, j)) for i in 1:3, j in 1:3] rtol = 1e-5
        @test diag(f.se_Σ[2]) ≈ 2 .* θ[4:6] .* sqrt.(diag(C))[4:6] rtol = 1e-5
    end

    @testset "the rotated model: $name" for name in (:one_kernel, :latent_unique, :kernel_plus_iid,
            :single_observations, :uneven_observations, :projection)
        rng = StableRNG(5)
        Yr, gr, Kr, _ = _rs_data(rng)
        ss = [S(Kr, gr; name = :k)]
        if name === :latent_unique
            ss = [S(Kr, gr; name = :k, unique = true)]
        elseif name === :kernel_plus_iid
            ss = [S(Kr, gr; name = :k), SourceCovariance(Matrix(1.0I, 30, 30); groups = 1:30, name = :unit, mode = :indep)]
        elseif name === :single_observations
            Yr, gr = Yr[:, 1:3:end], 1:10
            ss = [S(Kr, gr; name = :k, mode = :dep)]
        elseif name === :uneven_observations
            gr = [1; 1; 1; 1; gr[5:end-4]; 10; 10; 9; 8]
            ss = [S(Kr, gr; name = :k, mode = :indep)]
        elseif name === :projection
            P = rand(rng, 30, 10)
            ss = [SourceCovariance(Kr, P; name = :k, mode = :dep)]
        end
        M = _rs_engine(Yr, ss; unitlevel = name === :kernel_plus_iid)
        T = _RS._reml_rotate(M, size(Yr)...)
        @test T !== M
        for _ in 1:5
            θ = 0.7 .* randn(rng, _RS._reml_npar(M))
            @test _RS._reml_value(θ, T) ≈ _RS._reml_value(θ, M) rtol = 1e-10
        end
    end

    @testset "models that are not rotated" begin
        M = _rs_engine(Y, models.two_kernels(g))
        @test _RS._reml_rotate(M, p, n) === M
        seen = trues(p, n)
        seen[2, 5] = false
        M = _rs_engine(Y, models.latent(g); seen)
        @test _RS._reml_rotate(M, p, n) === M
        # the same matrix twice has common eigenvectors
        M = _rs_engine(Y, [S(K; name = :a), S(K; name = :b)])
        @test _RS._reml_rotate(M, p, n) !== M
        # many columns per level: the eigenvectors would cost more than they save
        long = repeat(1:3, 40)
        M = _rs_engine(randn(StableRNG(8), 2, 120), [S(Matrix(1.0I, 3, 3) .+ 0.3, long; name = :a)])
        @test _RS._reml_rotate(M, 2, 120) === M
        # levels or weights that differ between the rows of one column
        level = repeat(1:4; inner = 6)
        mixed = [mod1(level[i] + (i % 3 == 0), 4) for i in 1:24]
        W1 = repeat(Matrix(1.0I, 3, 3), 1, 8)
        W2 = W1 .* range(0.5, 2; length = 24)'
        C = Matrix(1.0I, 4, 4) .+ 0.3
        for (l, W) in ((mixed, W1), (level, W2))
            M = _RS._REMLModel(randn(StableRNG(9), 24), repeat(Matrix(1.0I, 3, 3), 8),
                [_RS._REMLTerm("t", l, W; C, K = 1)])
            @test _RS._reml_rotate(M, 3, 8) === M
        end
    end

    @testset "projections: $name" for name in (:mixed_membership, :weighted_nodes)
        rng = StableRNG(12)
        Yr, gr, Kr, _ = _rs_data(rng)
        P = name === :mixed_membership ? rand(rng, 30, 10) .* (rand(rng, 30, 10) .< 0.4) :
            [(0.5 + i / 20) * (gr[i] == j) for i in 1:30, j in 1:10]
        nodes = name === :mixed_membership ? 9 : 10
        P[:, (nodes + 1):10] .= 0                             # no unit reaches the last node
        ss = [SourceCovariance(Kr, P; name = :k, mode = :dep)]
        Ym = Matrix{Union{Missing, Float64}}(Yr)
        Ym[2, 5] = missing
        for Z in (Yr, Ym)
            f = _rs_quiet(() -> fit_gaussian_sources(Z; sources = ss, reml = true))
            v, β, V = _rs_dense(Z, _rs_parts(f, ss), f.sigma_eps)
            @test f.reml_loglik ≈ -v atol = 1e-7
            @test coef(f) ≈ β atol = 1e-7
            @test vcov(f) ≈ V rtol = 1e-6
            @test f.n_levels == [nodes]
            # no nearby covariance does better
            for _ in 1:10
                L = cholesky(Symmetric(f.Σ[1] + 1e-10I)).L .+ 0.02 .* LowerTriangular(randn(rng, 3, 3))
                @test _rs_dense(Z, [(_rs_S(ss[1]), L * L')], f.sigma_eps)[1] >= v - 1e-7
            end
        end
    end

    @testset "one source, few levels, several maxima" begin
        # From one start both searches stop 0.49 below the best maximum.
        J2 = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "reml_sources_two_maxima.json"), String))
        Y2 = reshape(Float64.(J2.Y), J2.p, :)
        K2_ = reshape(Float64.(J2.K), J2.levels, J2.levels)
        for algorithm in (:ai_reml, :lbfgs)
            f = fit_kernel_indep_gllvm(Y2, K2_, collect(1:J2.levels); reml = true, algorithm)
            @test f.reml_loglik ≈ J2.best atol = 1e-6
        end
    end

    @testset "profile_cross_rho reads a REML fit" begin
        m2, g2 = 16, repeat(1:16, 2)
        rng = StableRNG(5)
        A8 = Matrix(0.7I, 8, 8) .+ 0.3
        Y2 = randn(rng, 4, 32) .+ (randn(rng, 4, 2) * randn(rng, 2, m2))[:, g2]
        refit(K, r) = fit_kernel_latent_gllvm(Y2, K, g2, 2; reml = true)
        r = profile_cross_rho(A8, A8, rand(rng, 8, 8), refit; rho_grid = [0.0, 0.3, 0.6], keep_fits = true)
        @test r.table.logLik == [f.reml_loglik for f in r.fits]
        @test all(r.table.convergence) && r.best_rho == r.table.rho[argmax(r.table.logLik)]
        # a fit at the edge has a usable value too
        edge = _rs_quiet() do
            profile_cross_rho(A8, A8, ones(8, 8), (K, r) -> fit_kernel_dep_gllvm(Y2, K, g2; reml = true);
                rho_grid = [0.0, 0.3], keep_fits = true)
        end
        @test any(f.status === :boundary for f in edge.fits) && all(edge.table.convergence)
    end

    @testset "missing cells" begin
        rng = StableRNG(9)
        Yr, gr, Kr, K2r = _rs_data(rng)
        Ym = Matrix{Union{Missing, Float64}}(Yr)
        Ym[[2, 7, 8, 20, 41]] .= missing
        Ym[:, 4] .= missing
        for ss in ([S(Kr, gr; name = :k, mode = :dep)], [S(Kr, gr; name = :k), S(K2r, gr; name = :e, mode = :indep)])
            f, h = _rs_quiet() do
                Tuple(fit_gaussian_sources(Ym; sources = ss, reml = true, algorithm = a) for a in (:ai_reml, :lbfgs))
            end
            @test nobs(f) == count(!ismissing, Ym)
            v, β, V = _rs_dense(Ym, _rs_parts(f, ss), f.sigma_eps)
            @test f.reml_loglik ≈ -v atol = 1e-7
            @test coef(f) ≈ β atol = 1e-7
            @test vcov(f) ≈ V rtol = 1e-6
            @test h.reml_loglik ≈ f.reml_loglik atol = 1e-6
        end
        @test_throws ArgumentError fit_gaussian_sources(Ym; sources = [S(Kr, gr)])
    end

    @testset "fixed residual SD" begin
        ss = models.dep(g)
        f = fit_gaussian_sources(Y; sources = ss, reml = true, sigma_eps_fixed = 0.8)
        @test f.sigma_eps == 0.8 && f.sigma_fixed
        @test dof(f) == 3 + 6
        @test occursin("(fixed)", sprint(show, f))
        v, β, _ = _rs_dense(Y, _rs_parts(f, ss), 0.8)
        @test f.reml_loglik ≈ -v atol = 1e-7
        @test coef(f) ≈ β atol = 1e-7
        for k in 1:4
            Σ = f.Σ[1] + 0.02 .* (k <= 3 ? Matrix(Diagonal([j == k for j in 1:3])) : fill(1.0, 3, 3))
            @test -_rs_dense(Y, [(_rs_S(ss[1]), Σ)], 0.8)[1] < f.reml_loglik
        end
        # held at its REML estimate, the other estimates do not move
        a = fit_gaussian_sources(Y; sources = ss, reml = true)
        b = fit_gaussian_sources(Y; sources = ss, reml = true, sigma_eps_fixed = a.sigma_eps)
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-7
        @test b.Σ[1] ≈ a.Σ[1] rtol = 1e-5
        @test !a.sigma_fixed
    end

    @testset "units and order" begin
        fit(Y, K, groups = g) = fit_gaussian_sources(Y; reml = true,
            sources = [S(K, groups; name = :k, mode = :dep)])
        a = fit(Y, K)
        for c in (1e-4, 1e4)
            b = fit(c .* Y, K)
            @test b.reml_loglik ≈ a.reml_loglik - (p * n - p) * log(c) atol = 1e-6
            @test b.Σ[1] ≈ c^2 .* a.Σ[1] rtol = 1e-5
            @test b.sigma_eps ≈ c * a.sigma_eps rtol = 1e-5
            @test coef(b) ≈ c .* coef(a) rtol = 1e-6
            b = fit(Y, c .* K)
            @test b.reml_loglik ≈ a.reml_loglik atol = 1e-6
            @test b.Σ[1] ≈ a.Σ[1] ./ c rtol = 1e-5
        end
        order = sortperm(rand(StableRNG(1), n))
        b = fit(Y[:, order], K, g[order])
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-7
        @test b.Σ[1] ≈ a.Σ[1] rtol = 1e-5
        levels = [3, 1, 2, 12, 11, 10, 9, 8, 7, 6, 5, 4]
        b = fit(Y, K[levels, levels], invperm(levels)[g])
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-7
        t = [3, 1, 2]
        b = fit(Y[t, :], K)
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-7
        @test b.Σ[1] ≈ a.Σ[1][t, t] rtol = 1e-5
        @test coef(b) ≈ coef(a)[t] atol = 1e-6
    end

    @testset "variances at zero are named" begin
        # a residual SD that is given, and too large, leaves nothing for the source
        f0 = _rs_quiet(() -> fit_gaussian_sources(Y; sources = models.indep(g), reml = true, sigma_eps_fixed = 5.0))
        @test f0.status === :boundary && f0.sigma_eps == 5.0
        @test f0.boundary == ["ψ²[k] at trait$t" for t in 1:p] || f0.boundary == ["ψ²[k]"]
        Z = randn(StableRNG(41), p, n)
        Z .-= reduce(hcat, [mean(Z[:, g .== j]; dims = 2) for j in g])      # equal level means
        for (kw, name) in (((mode = :indep,), ["ψ²[k] at trait$t" for t in 1:p]),
                ((mode = :indep, common = true), ["ψ²[k]"]), ((mode = :dep,), "Σ[k] (rank 0 of 3)"),
                ((;), ["Λ[k] (rank 0 of 1)"]))
            f = _rs_quiet(() -> fit_gaussian_sources(Z; sources = [S(K; name = :k, kw...)], reml = true))
            @test f.status === :boundary && !f.converged
            name isa String ? (@test first(f.boundary) == name) : (@test f.boundary == name)
            @test iszero(f.Σ[1]) && all(isnan, f.se_Σ[1])
            @test all(isfinite, stderror(f))
            @test occursin("BOUNDARY", sprint(show, f))
        end
        @test_logs (:warn, r"variance at zero") fit_gaussian_sources(Z; reml = true,
            sources = [S(K; name = :k, mode = :indep)])
    end

    @testset "refusals" begin
        ss = models.latent(g)
        fit(; Y = Y, sources = ss, kw...) = fit_gaussian_sources(Y; sources, reml = true, kw...)
        I1 = Matrix(1.0I, n, n)
        confounded = [SourceCovariance(I1; groups = 1:n, name = :k, mode = :dep)]
        @test_throws "cannot estimate every variance" fit(sources = confounded)
        @test _rs_quiet(() -> fit(sources = confounded, sigma_eps_fixed = 0.3)) isa _RS.GaussianREMLTermsFit
        @test_throws "cannot estimate every variance" fit(sources = [S(K; name = :a), S(K; name = :b)])
        @test_throws "source names must be unique" fit(sources = [S(K; name = :a), S(K2; name = :a)])
        @test_throws "cannot be named :residual" fit(sources = [S(K; name = :residual)])
        @test_throws "is too small" fit(sigma_eps_fixed = 1e-7)
        @test_throws ArgumentError fit(sigma_eps_fixed = 0)
        @test_throws "start is not used" fit(start = zeros(7))
        @test_throws "g_tol is not used" fit(g_tol = 1e-3)
        @test_throws "optimizer is not used" fit(optimizer = :lbfgs)
        @test_throws "psi_sd_priors is not used" fit(psi_sd_priors = Dict())
        @test_throws "priors is not used" fit(priors = Dict())
        @test_throws "needs reml = true" fit_gaussian_sources(Y; sources = ss, algorithm = :ai_reml)
        @test_throws "algorithm must be" fit(algorithm = :newton)
        @test_throws "iterations must be" fit(iterations = 0)
        @test_throws "means fit Y exactly" fit(Y = repeat([1.0, 2.0, 3.0], 1, n))
        @test_throws "trait_names needs 3 different names" fit(trait_names = ["a", "b"])
        @test_throws "trait_names needs 3 different names" fit(trait_names = ["a", "a", "b"])
        @test _rs_quiet(() -> fit(iterations = 1)).status === :failed
    end

    @testset "every forwarding route gives the same fit" begin
        data = (; g)
        env = (; K, K2)
        ref(ss; Z = Y, kw...) = fit_gaussian_sources(Z; sources = ss, reml = true, kw...)
        same(a, b) = a.reml_loglik ≈ b.reml_loglik && a.Σ ≈ b.Σ && coef(a) ≈ coef(b) &&
            a.sigma_eps ≈ b.sigma_eps
        a = ref(models.dep(g))
        @test same(fit_kernel_dep_gllvm(Y, K, g; name = :k, reml = true), a)
        @test same(fit_kernel_latent_gllvm(Y, K, g, 3; name = :k, reml = true), a)
        @test same(fit_kernel_latent_gllvm(Y, K, g, 1; name = :k, reml = true), ref(models.latent(g)))
        @test same(fit_kernel_indep_gllvm(Y, K, g; name = :k, reml = true), ref(models.indep(g)))
        @test same(fit_kernel_indep_gllvm(Y, K, g; name = :k, common = true, reml = true), ref(models.scalar(g)))
        h = fit_kernel_dep_gllvm(Y, K, g; name = :k, reml = true, algorithm = :lbfgs)
        @test h.algorithm === :lbfgs
        @test same(fit_gaussian_structured(Y, data; structure = [:(kernel_dep(g, K = K, name = "k"))],
            kernel_env = env, reml = true), a)
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[1, 2] = missing
        am = ref(models.dep(g); Z = Ym)
        @test same(fit_kernel_dep_gllvm(Ym, K, g; name = :k, reml = true), am)
        @test same(fit_gaussian_structured(Ym, data; structure = [:(kernel_dep(g, K = K, name = "k"))],
            kernel_env = env, reml = true), am)
        # formula with sources
        z = (; x)
        f = gllvm(StatsModels.@formula(y ~ 1 + x), Y, z; sources = models.dep(g), reml = true)
        # an intercept per trait and one shared slope: the gllvmTMB `covariate` model
        @test same(f, ref(models.dep(g); X = Xcov))
        @test f.reml_loglik ≈ R.fits.covariate.logLik atol = 1e-6
        @test same(gllvm(StatsModels.@formula(y ~ 1), Y, NamedTuple(); sources = models.dep(g), reml = true), a)
        # quoted formulas
        q(ex; Z = Y, kw...) = gllvm(ex, Z, data; kernel_env = env, kernel_labels = 1:m, reml = true, kw...)
        one = q(:(y ~ 1 + phylo_dep(0 + trait | g, vcv = K)))
        @test one.term_names == [:phy] && same(one, a)
        @test same(q(:(y ~ 1 + animal_indep(0 + trait | g, A = K))), ref(models.indep(g)))
        # a quoted kernel pair needs a fixed residual SD
        kp = :(y ~ 1 + kernel_latent(g, K = K, d = 1, name = "k") + kernel_latent(g, K = K2, d = 1, name = "e"))
        two = q(kp; sigma_eps_fixed = 0.5)
        @test two.term_names == [:k, :e] && same(two, ref(models.two_kernels(g); sigma_eps_fixed = 0.5))
        # a quoted fixed term takes missing cells
        single = :(y ~ 1 + phylo_dep(0 + trait | g, vcv = K))
        @test q(single; Z = Ym).reml_loglik ≈ am.reml_loglik atol = 1e-8
        # selector routes refuse
        pair = :(y ~ 1 + phylo_latent(0 + trait | g, vcv = K, d = "auto") +
            latent(0 + trait | g, d = "auto"))
        @test_throws "reml = true is not available" q(pair)
        @test_throws "reml = true is not available" q(:(y ~ 1 + animal_latent(0 + trait | g, A = K, d = "auto") +
            latent(0 + trait | g, d = "auto")))
        for kw in ((; return_selection = true), (; criterion = :bic), (; mask = trues(p, n)))
            @test_throws "reml = true is not available" q(kp; sigma_eps_fixed = 0.5, kw...)
        end
        # So do the rank selectors over sources.
        for select in (fit_gllvm, select_lv)
            @test_throws "$select: reml = true is not available" select(Y, models.latent(g); ranks = (k = 1:1,), reml = true)
        end
    end

    @testset "reading a fit" begin
        names = ["a", "b", "c"]
        ss = models.latent(g)
        f = fit_gaussian_sources(Y; sources = ss, reml = true, trait_names = names)
        @test f.model === :sources && f.term_names == [:k] && f.row_names == [names]
        @test f.n_levels == [m]
        @test coef(f) == f.β && vcov(f) == f.vcov_β
        @test stderror(f) ≈ sqrt.(diag(f.vcov_β))
        @test confint(f) ≈ [coef(f) .- 1.959963984540054 .* stderror(f) coef(f) .+ 1.959963984540054 .* stderror(f)]
        @test loglikelihood(f) == f.reml_loglik
        @test nobs(f) == p * n && dof(f) == 3 + 3 + 1
        @test (@test_logs (:warn, r"restricted likelihood") match_mode = :any aic(f)) ≈ 2dof(f) - 2f.reml_loglik
        @test bic(f) ≈ log(nobs(f)) * dof(f) - 2f.reml_loglik
        @test occursin("GaussianREMLTermsFit(:sources, terms=k", sprint(show, f))
        S1 = extract_Sigma(f; level = :k)
        @test S1.Sigma == f.Σ[1] && extract_Sigma(f; level = :k, part = :shared).Sigma ≈ S1.Sigma
        @test iszero(extract_Sigma(f; level = :k, part = :unique).s)
        @test extract_Sigma(f; level = :residual).Sigma ≈ f.sigma_eps^2 * I
        @test_throws "level must be one of" extract_Sigma(f; level = :e)
        @test_throws "reml = false" _RS.gllvm_anova(f, f)

        # the same covariance in a maximum likelihood fit gives the same tables
        ml = fit_gaussian_sources(Y; sources = ss)
        ml = typeof(ml)((k === :trait_covariances ? [copy(f.Σ[1])] : getfield(ml, k) for k in fieldnames(typeof(ml)))...)
        sel = (; level = :k, row_traits = [1, 2], col_traits = [3])
        @test extract_Gamma(f; sel...) == extract_Gamma(ml; sel...) == f.Σ[1][1:2, 3:3]
        @test extract_Gamma(f; level = "k", row_traits = ["a"], col_traits = ["c"], trait_names = names) ==
              f.Σ[1][1:1, 3:3]
        kw = (; sel..., row_levels = [1, 2], col_levels = [3, 4])
        @test predict_cross_covariance(f, K; kw...) == predict_cross_covariance(ml, K; kw...)
        cc = (; level = :k, traits_i = [1, 2], traits_j = [3])
        @test extract_cross_correlations(f; cc...) == extract_cross_correlations(ml; cc...)
        @test extract_coevolution_modules(f; sel...) == extract_coevolution_modules(ml; sel...)
        @test_throws "no source named" extract_Gamma(f; level = :e, row_traits = [1], col_traits = [2])

        for unique_ss in (models.latent_unique(g), models.indep(g))
            u = _rs_quiet(() -> fit_gaussian_sources(Y; sources = unique_ss, reml = true))
            @test_throws "no separable shared covariance" extract_Gamma(u; sel...)
            @test_throws "no separable shared covariance" predict_cross_covariance(u, K; kw...)
            @test_throws "no separable shared covariance" extract_cross_correlations(u; cc...)
            @test_throws "no separable shared covariance" extract_coevolution_modules(u; sel...)
        end
    end

    @testset "relatedness between rows refuses" begin
        tree = augmented_phy("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);")
        W = randn(StableRNG(3), 4, 12)
        A = Matrix(1.0I, 4, 4) .+ 0.2
        why = "no mean by default"
        @test_throws why fit_phylo_dep_gllvm(W, tree; reml = true)
        @test_throws why fit_animal_dep_gllvm(W, A; reml = true)
        @test_throws why fit_animal_latent_gllvm(W, A, 1; reml = true)
        # with an X that is not an intercept per row, REML is not maximum likelihood
        @test_throws "then REML is maximum likelihood" fit_animal_dep_gllvm(W, A;
            X = randn(StableRNG(4), 4, 12, 1), reml = true)
        @test_throws "an intercept per row" fit_phylo_glm(W, tree; family = GLLVModels.Normal(), reml = true)
        kw = (; K = 1, K_phy = 1, Σ_phy = sigma_phy_dense(tree))
        @test_throws "one intercept for all cells" fit_gllvm(W; kw..., reml = true)
        # another family: the reason is the family, not the intercept
        for refused in (() -> fit_gllvm(round.(Int, abs.(W)); family = GLLVModels.Poisson(), kw..., reml = true),
                () -> gllvm(GLLVModels.@formula(y ~ 1), round.(Int, abs.(W)), (; z = ones(12));
                    family = GLLVModels.Poisson(), kw..., reml = true))
            @test_throws "Call a Gaussian fitter" refused()
        end
        # the reasons: no mean in the first kind of fit, one intercept in the second
        @test isempty(fit_phylo_dep_gllvm(W, tree).pars.β)
        @test length(fit_gllvm(W; kw...).pars.β) == 1
        @test_throws "reml = true is not available" fit_phylo_glm(round.(Int, abs.(W)), tree; reml = true)
    end

    @testset "maximum likelihood is unchanged" begin
        for ss in (models.latent_iid(g), models.dep(g))
            a = fit_gaussian_sources(Y; sources = ss)
            b = fit_gaussian_sources(Y; sources = ss, reml = false)
            @test b isa GaussianSourcesFit
            @test a.parameters == b.parameters && a.loglik == b.loglik
        end
        a, b = fit_kernel_dep_gllvm(Y, K, g), fit_kernel_dep_gllvm(Y, K, g; reml = false)
        @test a.parameters == b.parameters && a.loglik == b.loglik
        @test_throws ArgumentError fit_gaussian_structured(replace(Matrix{Union{Missing, Float64}}(Y), Y[1] => missing),
            (; g); structure = [:(kernel_dep(g, K = K, name = "k"))], kernel_env = (; K), reml = false)
    end
end
