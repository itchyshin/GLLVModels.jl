# `reml = true` for the spatial fitters (issue #2172). The dense side writes out the finite element
# matrices, the Matérn covariance and the restricted log-likelihood, and shares no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_spatial.jl
using Test, GLLVModels, LinearAlgebra
using Distributions: Normal, Poisson
using StableRNGs

# ---- dense side ---------------------------------------------------------------------------

# Linear elements: each basis function of a triangle is a + b x + c y, solved for from its corners.
function _rs_fem(nodes, tris, locs)
    n = size(nodes, 1)
    mass, stiff, A = zeros(n), zeros(n, n), zeros(size(locs, 1), n)
    for tri in eachrow(tris)
        T = hcat(ones(3), nodes[tri, :])
        area = abs(det(T)) / 2
        coef = inv(T)                                       # column i: basis function i
        mass[tri] .+= area / 3
        stiff[tri, tri] .+= area .* (coef[2:3, :]' * coef[2:3, :])
        for i in axes(locs, 1)
            w = coef' * [1; locs[i, :]]
            all(>=(-1e-9), w) && iszero(A[i, :]) && (A[i, tri] = w)
        end
    end
    return mass, stiff, A
end
# The field with τ = 1 at the sites.
function _rs_matern(nodes, tris, locs; α = 2)
    mass, stiff, A = _rs_fem(nodes, tris, locs)
    return function (κ)
        K = κ^2 * Diagonal(mass) + stiff
        Q = α == 1 ? K : K * Diagonal(1 ./ mass) * K
        C = A * (Symmetric(Q) \ A')
        return (C + C') / 2
    end
end

# Restricted log-likelihood of the observed cells of Y (traits × sites): an intercept per trait,
# field covariance S between traits, one residual SD. Returns the value, β and its covariance.
function _rs_ll(Y, seen, C, S, σ)
    p, n = size(Y)
    V = kron(C, S) + σ^2 * I
    X = repeat(Matrix(1.0I, p, p), n)
    c = findall(vec(seen))
    y, V, X = Float64.(vec(Y)[c]), Symmetric(V[c, c]), X[c, :]
    F = cholesky(V)
    XVX = Symmetric(X' * (F \ X))
    β = XVX \ (X' * (F \ y))
    r = y - X * β
    ll = -((length(y) - p) * log(2π) + logdet(F) + logdet(XVX) + dot(r, F \ r)) / 2
    return (; ll, β, cov_β = inv(XVX))
end

# The parameters of a fit, unpacked: log κ, the entries of S (a Cholesky factor with K columns,
# one variance per trait, or one variance), and log σ.
function _rs_unpack(x, p, kind, K)
    κ = exp(x[1])
    σ = exp(x[end])
    b = x[2:(end - 1)]
    kind === :common && return κ, Matrix(b[1]^2 * I, p, p), σ
    kind === :diag && return κ, Matrix(Diagonal(b .^ 2)), σ
    L = zeros(p, K)
    i = 0
    for k in 1:K, t in k:p
        L[t, k] = b[i += 1]
    end
    return κ, L * L', σ
end
function _rs_pack(f, kind, K)
    S = extract_Sigma(f; level = :spatial).Sigma
    b = if kind === :common
        [sqrt(S[1, 1])]
    elseif kind === :diag
        sqrt.(diag(S))
    else
        L = f.Λ[1]
        [L[t, k] for k in 1:K for t in k:size(L, 1)]
    end
    return vcat(log(f.relation.value), b, log(f.sigma_eps))
end

function _rs_hessian(g, x; h = 2e-4)
    n = length(x)
    H = zeros(n, n)
    e(i) = [j == i ? h * max(1, abs(x[i])) : 0.0 for j in 1:n]
    for i in 1:n, j in i:n
        a, b = e(i), e(j)
        H[i, j] = H[j, i] = (g(x + a + b) - g(x + a - b) - g(x - a + b) + g(x - a - b)) /
            (4 * a[i] * b[j])
    end
    return H
end

# The fit reproduces the dense value, means and covariance; nothing nearby is higher; with
# `se = true` the standard errors are those of the dense joint Hessian.
function _rs_check(f, Y, nodes, tris, locs, kind; K = 0, α = 2, se = false, tol = 1e-6)
    p, n = size(Y)
    seen = .!ismissing.(Y)
    Z = map(v -> ismissing(v) ? 0.0 : Float64(v), Y)
    C = _rs_matern(nodes, tris, locs; α)
    κ = f.relation.value
    S = extract_Sigma(f; level = :spatial).Sigma
    d = _rs_ll(Z, seen, C(κ), S, f.sigma_eps)
    @test f.reml_loglik ≈ d.ll atol = 1e-6
    @test f.reml_loglik == GLLVModels.loglikelihood(f)
    @test f.β ≈ d.β rtol = 1e-6
    @test f.nobs == count(seen)
    dense(x) = (v = _rs_unpack(x, p, kind, K); _rs_ll(Z, seen, C(v[1]), v[2], v[3]).ll)
    x = _rs_pack(f, kind, K)
    @test dense(x) ≈ f.reml_loglik atol = 1e-6
    rng = StableRNG(11)
    best = maximum(dense(x .+ step .* randn(rng, length(x)) .* max.(abs.(x), 0.3))
        for step in (1e-1, 1e-2, 1e-3) for _ in 1:40)
    @test best <= f.reml_loglik + tol
    se || return
    H = -_rs_hessian(dense, x)
    cov = inv(Symmetric(H))
    sd = sqrt.(diag(cov))
    @test f.relation.se ≈ κ * sd[1] rtol = 2e-2
    # delta method for the entries of S
    J = zeros(p^2, length(x))
    for i in eachindex(x)
        h = [j == i ? 1e-6 : 0.0 for j in eachindex(x)]
        J[:, i] = vec(_rs_unpack(x + h, p, kind, K)[2] - _rs_unpack(x - h, p, kind, K)[2]) ./ 2e-6
    end
    se_S = reshape(sqrt.(max.(diag(J * cov * J'), 0)), p, p)
    ok = .!isnan.(f.se_Σ[1])
    @test f.se_Σ[1][ok] ≈ se_S[ok] rtol = 2e-2
    # β also carries the uncertainty of κ
    b(ρ) = (v = _rs_unpack(vcat(ρ, x[2:end]), p, kind, K); _rs_ll(Z, seen, C(v[1]), v[2], v[3]).β)
    # Cov(β) = (X'V⁻¹X)⁻¹ + Var(log κ) b b' with b = dβ̂ / dlog κ along θ̂(κ)
    dθ = -(H[2:end, 2:end] \ H[2:end, 1])
    h = 1e-4
    move(s) = (v = _rs_unpack(vcat(x[1] + s, x[2:end] + s * dθ), p, kind, K);
        _rs_ll(Z, seen, C(v[1]), v[2], v[3]).β)
    slope = (move(h) - move(-h)) ./ 2h
    @test f.vcov_β ≈ d.cov_β + cov[1, 1] * slope * slope' rtol = 2e-2
    if kind !== :loadings
        @test f.relation.tau ≈ 1 ./ sqrt.(diag(S))
        @test f.relation.se_tau ≈ diag(se_S) ./ (2 .* diag(S) .^ 1.5) rtol = 2e-2
    else
        @test f.relation.tau == ones(p)
        @test all(isnan, f.relation.se_tau)
    end
    return
end

# ---- data ---------------------------------------------------------------------------------

# Sites on the unit square and a field with loadings L at range κ.
function _rs_data(seed; p = 3, n = 60, κ = 5.0, L = [1.0; 0.7; -0.5;;], σ = 0.3)
    rng = StableRNG(seed)
    locs = rand(rng, n, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 8, ny = 8)
    C = _rs_matern(nodes, tris, locs)(κ)
    C ./= sum(diag(C)) / n
    F = cholesky(Symmetric(C + 1e-10I)).L
    Y = (F * randn(rng, n, size(L, 2)) * L')' .+ σ .* randn(rng, p, n) .+ [0.5, -1.0, 2.0][1:p]
    return (; Y = Matrix(Y), locs, nodes, tris)
end

const _RS_TERM_INDEP = :(spatial_indep(0 + trait | coords))

@testset "Gaussian REML, spatial fields" begin
    D = _rs_data(3; L = [1.0 0.0; 0.6 0.8; -0.5 0.4])
    (; Y, locs, nodes, tris) = D
    Ym = Matrix{Union{Missing, Float64}}(Y)
    Ym[1, 1:6] .= missing
    Ym[2, 10] = missing
    Ym[:, 12] .= missing                                   # a site with nothing observed

    @testset "one trait" begin
        f = fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = true)
        @test f isa GLLVModels.GaussianREMLTermsFit
        @test f.model === :spatial && f.term_names == [:spatial] && f.coefnames == ["(Intercept)"]
        @test f.status === :interior && f.converged
        @test f.relation.parameter === :kappa && f.relation.alpha == 2
        @test f.npar == 4 && GLLVModels.dof(f) == 4
        _rs_check(f, Y[1:1, :], nodes, tris, locs, :common; se = true)
        g = fit_spde_gaussian(Ym[1, :], nodes, tris, locs; reml = true, algorithm = :lbfgs)
        @test g.algorithm === :lbfgs
        _rs_check(g, Ym[1:1, :], nodes, tris, locs, :common)
        msk = trues(size(Y, 2))
        msk[1:6] .= false
        msk[12] = false
        h = fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = true, mask = msk)
        @test h.reml_loglik ≈ g.reml_loglik atol = 1e-6
        a = fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = true, α = 1)
        @test a.relation.alpha == 1
        _rs_check(a, Y[1:1, :], nodes, tris, locs, :common; α = 1)
    end

    @testset "indep and scalar" begin
        f = spatial_indep(Y, nodes, tris, locs; reml = true)
        _rs_check(f, Y, nodes, tris, locs, :diag; se = true)
        @test all(isnan, f.se_Σ[1][.!I(3)]) && f.npar == 3 + 3 + 1 + 1
        s = spatial_scalar(Y, nodes, tris, locs; reml = true)
        _rs_check(s, Y, nodes, tris, locs, :common; se = true)
        @test s.npar == 3 + 1 + 1 + 1
        c = spatial_indep(Y, nodes, tris, locs; common = true, reml = true)
        @test c.reml_loglik == s.reml_loglik
        t = spatial_indep(_RS_TERM_INDEP, Y, nodes, tris, locs; reml = true)
        @test t.reml_loglik == f.reml_loglik
        u = spatial_scalar(:(spatial_scalar(0 + trait | coords)), Y, nodes, tris, locs; reml = true)
        @test u.reml_loglik == s.reml_loglik
        m = spatial_indep(Ym, nodes, tris, locs; reml = true)
        _rs_check(m, Ym, nodes, tris, locs, :diag; se = true)
        l = spatial_indep(Y, nodes, tris, locs; reml = true, algorithm = :lbfgs)
        @test l.algorithm === :lbfgs
        @test l.reml_loglik ≈ f.reml_loglik atol = 1e-5
    end

    @testset "latent and dep" begin
        for K in 1:2
            f = spatial_latent(Y, nodes, tris, locs; d = K, family = Normal(), reml = true)
            @test size(f.Λ[1]) == (3, K) && all(>=(0), diag(f.Λ[1]))
            @test extract_Sigma(f; level = :spatial, part = :shared).Sigma ≈ f.Λ[1] * f.Λ[1]'
            @test extract_Sigma(f; level = :residual).Sigma ≈ Matrix(f.sigma_eps^2 * I, 3, 3)
            _rs_check(f, Y, nodes, tris, locs, :loadings; K, se = f.status === :interior, tol = 1e-5)
            g = fit_spde_latent_gllvm(Y, nodes, tris, locs; K, family = Normal(), reml = true)
            @test g.reml_loglik == f.reml_loglik
            h = spatial_latent(:(spatial_latent(0 + trait | coords, d = $K)), Y, nodes, tris, locs;
                family = Normal(), reml = true)
            @test h.reml_loglik == f.reml_loglik
        end
        m = fit_spde_latent_gllvm(Ym, nodes, tris, locs; K = 1, family = Normal(), reml = true)
        _rs_check(m, Ym, nodes, tris, locs, :loadings; K = 1, se = true)
        l = fit_spde_latent_gllvm(Y, nodes, tris, locs; K = 1, family = Normal(), reml = true,
            algorithm = :lbfgs)
        @test l.algorithm === :lbfgs
        _rs_check(l, Y, nodes, tris, locs, :loadings; K = 1, tol = 1e-5)
        d = spatial_dep(Y, nodes, tris, locs; family = Normal(), reml = true)
        _rs_check(d, Y, nodes, tris, locs, :loadings; K = 3, tol = 1e-5)
        e = spatial_dep(:(spatial_dep(0 + trait | coords)), Y, nodes, tris, locs;
            family = Normal(), reml = true)
        @test e.reml_loglik == d.reml_loglik
        # One field in the data: the unstructured covariance ends below full rank.
        D1 = _rs_data(7)
        b = @test_logs (:warn,) match_mode = :any spatial_dep(D1.Y, D1.nodes, D1.tris, D1.locs;
            family = Normal(), reml = true)
        @test b.status === :boundary && !b.converged && !isempty(b.boundary)
        _rs_check(b, D1.Y, D1.nodes, D1.tris, D1.locs, :loadings; K = 3, tol = 1e-5)
    end

    @testset "units of y and of the coordinates" begin
        f = spatial_indep(Y, nodes, tris, locs; reml = true)
        a = spatial_indep(1000 .* Y .+ 5, nodes, tris, locs; reml = true)
        @test a.relation.value ≈ f.relation.value rtol = 1e-5
        @test a.Σ[1] ≈ 1e6 .* f.Σ[1] rtol = 1e-4
        @test a.sigma_eps ≈ 1000 * f.sigma_eps rtol = 1e-5
        @test a.β ≈ 1000 .* f.β .+ 5 rtol = 1e-5
        @test a.reml_loglik ≈ f.reml_loglik - (f.nobs - 3) * log(1000) atol = 1e-5
        @test a.relation.se ≈ f.relation.se rtol = 1e-3
        for s in (1e-3, 1e4)
            b = spatial_indep(Y, s .* nodes, tris, s .* locs; reml = true)
            @test b.reml_loglik ≈ f.reml_loglik atol = 1e-5
            @test b.relation.value ≈ f.relation.value / s rtol = 1e-4
            @test b.relation.se ≈ f.relation.se / s rtol = 1e-3
            @test b.relation.tau ≈ f.relation.tau .* s rtol = 1e-4
            @test b.β ≈ f.β rtol = 1e-5
        end
        c = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Normal(), reml = true)
        d = fit_spde_latent_gllvm(0.01 .* Y, 100 .* nodes, tris, 100 .* locs; family = Normal(),
            reml = true)
        @test d.reml_loglik ≈ c.reml_loglik - (c.nobs - 3) * log(0.01) atol = 1e-5
        @test d.Σ[1] ≈ c.Σ[1] .* (0.01 / 100)^2 rtol = 1e-4
    end

    @testset "no field" begin
        rng = StableRNG(2)
        Z = randn(rng, 3, 60)
        f = @test_logs (:warn,) match_mode = :any spatial_indep(Z, nodes, tris, locs;
            common = true, reml = true)
        @test f.status === :boundary && !f.converged
        @test isnan(f.relation.value) && isnan(f.relation.se) && all(isnan, f.relation.tau)
        @test all(iszero, f.Σ[1]) && all(isnan, f.se_Σ[1])
        @test "ψ²[spatial]" in f.boundary
        r = Z .- sum(Z; dims = 2) ./ 60
        s² = sum(abs2, r) / 177
        @test f.sigma_eps^2 ≈ s² rtol = 1e-6
        @test f.reml_loglik ≈ -(177 * log(2π * s²) + 3 * log(60) + 177) / 2 atol = 1e-6
        @test f.npar == 6
    end

    @testset "ends of the range" begin
        # Every site its own effect, shared by the traits: a range below the spacing of the sites.
        rng = StableRNG(5)
        Z = randn(rng, 1, 60) .* [1.0, 1.0, 1.0] .+ 0.2 .* randn(rng, 3, 60)
        f = @test_logs (:warn,) match_mode = :any spatial_latent(Z, nodes, tris, locs;
            family = Normal(), reml = true)
        # A slope across the domain: a field with a range far beyond it.
        g = @test_logs (:warn,) match_mode = :any spatial_indep(
            [1.0, 1.0, 1.0] .* (6 .* locs[:, 1]') .+ 0.3 .* randn(rng, 3, 60), nodes, tris, locs;
            common = true, reml = true)
        size_ = maximum(maximum(nodes; dims = 1) .- minimum(nodes; dims = 1))
        edges = [norm(nodes[t[a], :] - nodes[t[b], :]) for t in eachrow(tris)
                 for (a, b) in ((1, 2), (2, 3), (3, 1))]
        for (fit, κ) in ((f, 100 / minimum(edges)), (g, 0.1 / size_))
            @test fit.status === :boundary && "range" in fit.boundary
            @test fit.relation.value ≈ κ
            @test isnan(fit.relation.se)
            @test all(isfinite, fit.β)
        end
        # A range end and a variance at zero together: both are named.
        rng = StableRNG(1)
        b = @test_logs (:warn,) match_mode = :any spatial_indep(
            vcat((6 .* locs[:, 1] .+ 0.3 .* randn(rng, 60))',
                (6 .* locs[:, 2] .+ 0.3 .* randn(rng, 60))', randn(rng, 60)'),
            nodes, tris, locs; reml = true)
        @test "range" in b.boundary && "ψ²[spatial] at trait3" in b.boundary
    end

    @testset "messages and readers" begin
        f = spatial_indep(Y, nodes, tris, locs; reml = true)
        g = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Normal(), reml = true)
        @test coef(f) == f.β && vcov(f) == f.vcov_β
        @test confint(f)[:, 1] ≈ f.β .- 1.959963984540054 .* stderror(f)
        @test (@test_logs (:warn,) match_mode = :any GLLVModels.aic(f)) ≈
            2 * f.npar - 2 * f.reml_loglik
        @test occursin("κ=", sprint(show, f)) && occursin(":spatial", sprint(show, f))
        throws(h, needle) = @test occursin(needle, try
            h()
            "no error"
        catch err
            sprint(showerror, err)
        end)
        for h in (() -> spatial_latent(Y, nodes, tris, locs; reml = true),
                () -> fit_spde_latent_gllvm(Y, nodes, tris, locs; reml = true),
                () -> spatial_dep(Y, nodes, tris, locs; reml = true),
                () -> spatial_indep(Y, nodes, tris, locs; family = Poisson(), reml = true),
                () -> spatial_scalar(Y, nodes, tris, locs; family = Poisson(), reml = true))
            throws(h, "reml = true needs family = Normal(); got Poisson")
        end
        for (key, value) in ((:κ_init, 1.0), (:τ_init, 1.0), (:g_tol, 1e-3))
            needle = "$key is not used with reml = true"
            throws(() -> fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = true,
                (key => value,)...), needle)
            throws(() -> spatial_indep(Y, nodes, tris, locs; reml = true, (key => value,)...), needle)
            throws(() -> spatial_latent(Y, nodes, tris, locs; family = Normal(), reml = true,
                (key => value,)...), needle)
        end
        for (key, value) in ((:newton_maxiter, 3), (:newton_tol, 1e-3), (:N, ones(3, 60)))
            throws(() -> fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Normal(),
                reml = true, (key => value,)...), "$key is not used with reml = true")
        end
        throws(() -> fit_spde_gaussian(Y[1, :], nodes, tris, locs; algorithm = :lbfgs),
            "needs reml = true")
        throws(() -> spatial_indep(Y, nodes, tris, locs; algorithm = :lbfgs), "needs reml = true")
        throws(() -> spatial_indep(Y, nodes, tris, locs; reml = true, algorithm = :newton),
            "algorithm must be")
        throws(() -> fit_spde_latent_gllvm(Y, nodes, tris, locs; K = 4, family = Normal(),
            reml = true), "K must lie in 1:3")
        throws(() -> fit_spde_gaussian(Y[1, :], nodes, tris, locs; mask = trues(60)), "mask")
        throws(() -> spatial_indep(Y, nodes, tris, locs; mask = trues(3, 60)), "mask")
        throws(() -> spatial_indep(Y[:, 1:5], nodes, tris, locs; reml = true), "locs must be")
        throws(() -> fit_spde_gaussian(fill(Inf, 60), nodes, tris, locs; reml = true), "finite")
        throws(() -> spatial_indep(Y, nodes, tris, locs; reml = true, iterations = 0), "iterations")
        for (name, h) in ("getLV" => () -> getLV(g, Y, locs),
                "predict" => () -> GLLVModels.predict(g, Y, locs),
                "predict_spatial" => () -> predict_spatial(g, Y, locs, locs),
                "confint_spde_latent" => () -> confint_spde_latent(g, Y, locs),
                "coef_table" => () -> GLLVModels.coef_table(g, Y, locs),
                "simulate" => () -> GLLVModels.simulate(g),
                "bootstrap_ci" => () -> GLLVModels.bootstrap_ci(g))
            throws(h, "$name is not available for a REML fit (:spatial)")
        end
        # The maximum likelihood fitters return what they returned before.
        @test fit_spde_gaussian(Y[1, :], nodes, tris, locs) isa SPDEGaussianFit
        @test spatial_indep(Y, nodes, tris, locs) isa SPDEIndepFit
        @test fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Normal()) isa SPDELatentFit
    end

    @testset "an open end of the range is warned about" begin
        # 24 sites, two traits, a field of short range; 10% of the cells missing.
        g = range(-0.1, 1.1, length = 6)
        nodes = hcat([x for y in g for x in g], [y for y in g for x in g])
        tris = permutedims(reduce(hcat, [v for j in 1:5 for i in 1:5 for v in (
            [i + 6(j - 1), i + 1 + 6(j - 1), i + 6j], [i + 1 + 6(j - 1), i + 1 + 6j, i + 6j])]))
        rng = StableRNG(1026)
        locs = rand(rng, 24, 2)
        C = _rs_matern(nodes, tris, locs)(30.0)
        C ./= sum(diag(C)) / 24
        U = (cholesky(Symmetric(C + 1e-9I)).L * randn(rng, 24, 2))'
        Y = U + 0.2 * randn(rng, 2, 24)
        Y = ifelse.(rand(rng, 2, 24) .< 0.1, missing, Y)
        f = @test_logs (:warn, r"no limit to the range towards short ranges") match_mode = :any spatial_scalar(
            Y, nodes, tris, locs; reml = true)
        @test f.status === :interior && f.converged
        # Both ends well below the maximum: no warning.
        D = _rs_data(3)
        @test_logs min_level = Base.CoreLogging.Warn spatial_indep(D.Y, D.nodes, D.tris, D.locs; reml = true)
    end

    @testset "means far from zero, exact means, arguments" begin
        (; Y, locs, nodes, tris) = _rs_data(3)
        a = spatial_indep(Y, nodes, tris, locs; reml = true)
        b = spatial_indep(Y .+ 1e8, nodes, tris, locs; reml = true)
        @test b.status === a.status === :interior
        @test b.relation.se ≈ a.relation.se rtol = 1e-5
        @test b.relation.value ≈ a.relation.value rtol = 1e-6
        @test b.β ≈ a.β .+ 1e8 rtol = 1e-12
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-5
        exact = repeat([1.0, 2.0, 3.0], 1, size(Y, 2))
        for f in (() -> spatial_indep(exact, nodes, tris, locs; reml = true),
                () -> fit_spde_gaussian(fill(2.0, size(Y, 2)), nodes, tris, locs; reml = true))
            @test_throws "the means fit Y exactly" f()
        end
        @test_throws "got \"lbfgs\"" spatial_indep(Y, nodes, tris, locs; reml = true,
            algorithm = "lbfgs")
        ones_ = ones(Int, size(Y))
        for f in (() -> spatial_indep(Y, nodes, tris, locs; reml = true, mask = ones_),
                () -> fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = true, mask = ones_[1, :]),
                () -> spatial_latent(Y, nodes, tris, locs; d = 1, family = Normal(), reml = true,
                    mask = ones_))
            @test_throws "mask must hold true and false" f()
        end
        for f in (() -> fit_spde_gaussian(Y[1, :], nodes, tris, locs; reml = 1),
                () -> spatial_indep(Y, nodes, tris, locs; reml = 1),
                () -> spatial_scalar(Y, nodes, tris, locs; reml = 1),
                () -> fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Normal(), reml = 1))
            @test_throws "reml must be true or false" f()
        end
        @test_throws "extract_ordination is not available" extract_ordination(a, Y)
        @test_throws "aicc is not available" GLLVModels.StatsAPI.aicc(a)
        @test_throws "takes only level, not method" confint(a; method = :profile)
        @test size(confint(a; level = 0.9)) == (3, 2)
    end
end
