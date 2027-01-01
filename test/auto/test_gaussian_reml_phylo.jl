# REML with a tree, pedigree or sparse precision between the columns of Y (issue #2172):
# fit_phylo_latent_gllvm, fit_gllvm(phylo = ...), gllvm(@formula; phylo = ...) and
# fit_joint_phylo_grouped_gaussian. The reference values are from gllvmTMB 0.9.3 with REML = TRUE
# (test/fixtures/gllvmTMB_reml_phylo.R); the dense restricted likelihoods are written without
# package code.
using GLLVModels, LinearAlgebra, SparseArrays, Random, Statistics, DelimitedFiles, Logging, Test
using ForwardDiff, JSON3

# Dense value, score, AI and Hessian, shared with test_gaussian_reml_general.jl.
isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

const _RPH = GLLVModels
const _RPH_DIR = joinpath(@__DIR__, "..", "fixtures", "reml_phylo_2172")
_rph_file(name) = joinpath(_RPH_DIR, name)
_rph_quiet(f) = with_logger(f, NullLogger())
const _RPH_R = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_phylo.json"),
    String)).fits
_rph_se(f) = sqrt.(diag(f.vcov_β))

# A fit against gllvmTMB: value, means, their standard errors, the tree covariance and its
# standard errors (gllvmTMB: observed information and the delta method), residual SDs.
function _rph_against_R(f, r; X = 1:length(f.β))
    p = length(f.row_names[1])
    @test f.reml_loglik ≈ r.logLik atol = 2e-7
    @test f.β[X] ≈ Float64.(r.beta) atol = 1e-5
    @test _rph_se(f)[X] ≈ Float64.(r.beta_se) rtol = 1e-4
    @test extract_Sigma(f; level = :phylo).Sigma ≈ reshape(Float64.(r.Sigma_phy), p, p) rtol = 1e-4
    r.Sigma_phy_se === nothing ||
        @test f.se_Σ[1] ≈ reshape(Float64.(r.Sigma_phy_se), p, p) rtol = 2e-3
    # gllvmTMB gives a per-trait residual as a variance per trait beside a small fixed SD.
    residual = isempty(r.sd_B) ? fill(r.sigma_eps^2, p) : Float64.(r.sd_B) .^ 2 .+ r.sigma_eps^2
    @test diag(extract_Sigma(f; level = :residual).Sigma) ≈ residual rtol = 1e-4
end

# Restricted log-likelihood of y[o] ~ N(X[o, :]β, V[o, o]).
function _rph_dense(y, X, V, o = eachindex(y))
    y, X, V = y[o], X[o, :], V[o, o]
    F = cholesky(Symmetric(V)); S = cholesky(Symmetric(X' * (F \ X)))
    r = y - X * (S \ (X' * (F \ y)))
    return -0.5 * ((length(y) - size(X, 2)) * log(2π) + logdet(F) + logdet(S) + dot(r, F \ r))
end

# V of vec(Y): C between the species of the columns, each grouping independent between its levels.
function _rph_V(C, s, Σ, residual, groupings = [])
    V = kron(C[s, s], Σ) + kron(Matrix(1.0I, length(s), length(s)), Diagonal(residual))
    for (g, T) in groupings
        V += kron(Float64.(g .== g'), Diagonal(T))
    end
    return V
end

# The dense value of a fit, from the covariances it reports.
function _rph_dense_fit(f, Y, C, s; groupings = (), X = nothing)
    p, n = size(Y)
    D = X === nothing ? kron(ones(n), Matrix(1.0I, p, p)) : X
    Σ = extract_Sigma(f; level = :phylo).Sigma
    e = diag(extract_Sigma(f; level = :residual).Sigma)
    terms = [(g, diag(extract_Sigma(f; level = name).Sigma)) for (name, g) in groupings]
    o = findall(!ismissing, vec(Y))
    return _rph_dense(Float64.(coalesce.(vec(Y), 0.0)), D, _rph_V(C, s, Σ, e, terms), o)
end

# A random tree as a precision bundle (root dropped, not ultrametric), and its tip covariance.
function _rph_tree(rng, n)
    free, next = collect(1:n), n
    parent, len = zeros(Int, 2n - 1), zeros(2n - 1)
    while length(free) > 1
        next += 1
        for _ in 1:2
            child = popat!(free, rand(rng, 1:length(free)))
            parent[child], len[child] = next, 0.2 + rand(rng)
        end
        push!(free, next)
    end
    Q = zeros(2n - 2, 2n - 2)                              # node 2n - 1 is the root
    for c in 1:(2n - 2)
        w, pa = 1 / len[c], parent[c]
        Q[c, c] += w
        pa == 2n - 1 && continue
        Q[pa, pa] += w; Q[c, pa] -= w; Q[pa, c] -= w
    end
    I_, J_, V_ = findnz(sparse(Q))
    phy = _RPH.PrecisionPhy(I_, J_, V_, 2n - 2, n, ["n$i" for i in 1:(2n - 2)],
        logdet(cholesky(Symmetric(Q))), 1.0, collect(1:n))
    return phy, Matrix(inv(Symmetric(Q)))[1:n, 1:n]
end

@testset "REML phylo: gllvmTMB values, phylo_latent" begin
    Y = readdlm(_rph_file("latent_Y.csv"), ',', Float64)
    obs = readdlm(_rph_file("latent_obs.csv"), ',')
    species, x = String.(obs[:, 1]), Float64.(obs[:, 2])
    raw = readdlm(_rph_file("latent_A.csv"), ',')
    tips, A = String.(raw[:, 1]), Float64.(raw[:, 2:end])
    tree = String(strip(read(_rph_file("latent_tree.nwk"), String)))
    p, n = size(Y)
    fit(Y = Y; kw...) = _rph_quiet(() -> fit_phylo_latent_gllvm(Y, species; reml = true, kw...))
    Xx = hcat(kron(ones(n), Matrix(1.0I, p, p)), kron(x, ones(p)))

    dense = (; tip_labels = tips)
    for (kw, r) in (((; tree), :latent_d1), ((; tree, d = 2), :latent_d2),
            ((; tree, X = Xx), :latent_x), ((; vcv = A, dense...), :latent_vcv),
            ((; A, dense...), :latent_vcv), ((; Ainv = inv(Symmetric(A)), dense...), :latent_vcv))
        f = fit(; kw...)
        @test f isa GaussianREMLTermsFit
        @test f.model === :phylo && f.converged
        _rph_against_R(f, _RPH_R[r])
        g = fit(; kw..., algorithm = :lbfgs)
        @test g.algorithm === :lbfgs && f.algorithm === :ai_reml
        @test g.reml_loglik ≈ f.reml_loglik atol = 1e-6
        @test f.reml_loglik >= g.reml_loglik - 1e-7
    end
    # A dense matrix gets the ridge of maximum likelihood (1e-8), which shows in the value.
    v = fit(; vcv = A, dense...)
    at = [findfirst(==(k), tips) for k in species]
    @test v.reml_loglik ≈ _rph_dense_fit(v, Y, A + 1e-8I, at) atol = 1e-8
    # The order of the labels of a dense matrix does not matter.
    o = randperm(Xoshiro(5), length(tips))
    for kw in ((; vcv = A[o, o]), (; Ainv = inv(Symmetric(A[o, o]))))
        @test fit(; kw..., tip_labels = tips[o]).reml_loglik ≈ v.reml_loglik atol = 1e-7
    end
    @test fit(; tree, species_levels = reverse(tips)).reml_loglik ≈ _RPH_R.latent_d1.logLik atol = 2e-7
    @test fit(; vcv = A, tip_labels = tips, species_levels = reverse(tips)).reml_loglik ≈
        v.reml_loglik atol = 1e-7
    # gllvmTMB may stop short at a boundary, so the comparison is one-sided there.
    u = fit(; tree, unique = true)
    @test u.status === :boundary && u.boundary == ["ψ²[phylo] at trait3"]
    @test u.reml_loglik >= _RPH_R.latent_unique.logLik - 1e-7
    @test u.reml_loglik ≈ _RPH_R.latent_unique.logLik atol = 2e-6
    @test u.β ≈ Float64.(_RPH_R.latent_unique.beta) atol = 1e-4
    @test _rph_se(u) ≈ Float64.(_RPH_R.latent_unique.beta_se) rtol = 1e-3

    Ym = Matrix{Union{Missing, Float64}}(Y)
    Ym[[2, 7, 11, 40]] .= missing
    m = fit(Ym; tree)
    _rph_against_R(m, _RPH_R.latent_missing)
    @test m.nobs == length(Y) - 4
    @test fit(Ym; vcv = A, tip_labels = tips).reml_loglik ≈ m.reml_loglik atol = 1e-6

    # One residual SD per trait: fit_gllvm(phylo = ...) on the same tree.
    phy, labels = _RPH._phylo_latent_tree_precision(tree)
    id = [findfirst(==(k), labels) for k in species]
    pt = fit_gllvm(Y; phylo = phy, species_id = id, reml = true)
    _rph_against_R(pt, _RPH_R.latent_per_trait)
    @test dof(pt) == 3p
    # Declared species without data are integrated out.
    @test fit(; tree, species_levels = tips).reml_loglik ≈ _RPH_R.latent_unused.logLik atol = 2e-7
    keyword = fit_phylo_latent_keyword(Y, species, phylo_latent(:species); tree, reml = true)
    @test keyword.reml_loglik ≈ -230.344431193 atol = 2e-7
    # The quoted formula with a tree and a latent term still goes to the sources fitter.
    quoted = _rph_quiet(() -> gllvm(
        :(y ~ 1 + phylo_latent(species, vcv = K) + latent(species, d = 1, unique = false)), Y,
        (species = species,); kernel_env = (K = A,), kernel_labels = tips, reml = true))
    @test quoted isa GaussianREMLTermsFit && quoted.model === :sources

    # Units of Y.
    base = fit(; tree)
    for c in (1e4, 1e-4)
        f = fit(c .* Y; tree)
        @test f.reml_loglik ≈ base.reml_loglik - (length(Y) - p) * log(c) atol = 1e-6
        @test extract_Sigma(f; level = :phy).Sigma ≈ c^2 .* extract_Sigma(base; level = :phy).Sigma rtol = 1e-5
        @test f.sigma_eps ≈ c * base.sigma_eps rtol = 1e-6
    end

    # Refusals.
    @test_throws ArgumentError fit(; tree, start = zeros(3))
    @test_throws ArgumentError fit(; tree, g_tol = 1e-8)
    @test_throws ArgumentError fit_phylo_latent_gllvm(Y, species; tree, algorithm = :lbfgs)
    @test_throws "missing" fit_phylo_latent_gllvm(Ym, species; tree)
    @test_throws ArgumentError fit(; tree, rho = 0.5)
    @test_throws ArgumentError fit(; tree, d = p + 1)
    @test_throws ArgumentError fit(; tree, vcv = A, tip_labels = tips)
    @test_throws "GJL-GATE-PHYLO-TREE-PRECISION-FLOAT64" fit_phylo_latent_gllvm(
        [1.0 2.0 3.0 4.0], ["a", "b", "c", "d"]; reml = true,
        tree = "((a:1e-17,b:1e-17):1.0,(c:0.5,d:0.5):0.5);")
end

@testset "REML phylo: pedigree" begin
    raw = readdlm(_rph_file("ped.csv"), ','; header = true)[1]
    parent(v) = [s == "" ? missing : String(s) for s in v]
    ped = (id = String.(raw[:, 1]), sire = parent(raw[:, 2]), dam = parent(raw[:, 3]))
    Y = readdlm(_rph_file("ped_Y.csv"), ',', Float64)
    species = String.(vec(readdlm(_rph_file("ped_obs.txt"))))
    A = pedigree_to_A(ped)
    f = fit_phylo_latent_gllvm(Y, species; A, tip_labels = ped.id, reml = true)
    _rph_against_R(f, _RPH_R.ped)
    # The sparse inverse of A as a precision, ancestors without data included. (It is built here
    # from A: pedigree_to_Ainv_sparse orders the individuals its own way and returns no labels.)
    Q = sparse(map(v -> abs(v) < 1e-9 ? 0.0 : v, inv(Symmetric(Matrix(A)))))
    I_, J_, V_ = findnz(Q)
    n = length(ped.id)
    phy = _RPH.PrecisionPhy(I_, J_, V_, n, n, ped.id, logdet(cholesky(Symmetric(Q))), 1.0,
        collect(1:n))
    at = [findfirst(==(s), ped.id) for s in species]
    g = _RPH.fit_precision_multivariate(Y, phy; species_id = at, residual_mode = :shared,
        reml = true)
    _rph_against_R(g, _RPH_R.ped)
    @test g.reml_loglik ≈ _rph_dense_fit(g, Y, Matrix(A), at) atol = 1e-7
end

@testset "REML phylo: gllvmTMB values, precision routes" begin
    Y = permutedims(readdlm(_rph_file("joint_Y.tsv"), '\t', Float64))
    A = readdlm(_rph_file("joint_A.tsv"), '\t', Float64)
    index = readdlm(_rph_file("joint_idx.tsv"), '\t', Int)
    s, g = index[:, 1], index[:, 2]
    n = size(A, 1)
    K = Symmetric(A + 1e-8I)                          # gllvmTMB adds this ridge to vcv
    Q = Matrix(inv(K))
    phy = _RPH.PrecisionPhy(repeat(1:n, n), repeat(1:n; inner = n), vec(Q), n, n,
        ["s$i" for i in 1:n], -logdet(cholesky(K)), 1.0, collect(1:n))
    f = _RPH.fit_precision_multivariate(Y, phy; species_id = s, residual_mode = :shared,
        reml = true)
    _rph_against_R(f, _RPH_R.joint)
    j = _RPH.fit_joint_phylo_grouped_gaussian(Y, phy; species_id = s, residual_mode = :shared,
        terms = [GroupingTerm(:unit; mode = :indep)], unit = g, reml = true)
    _rph_against_R(j, _RPH_R.joint_grouped)
    @test j.term_names == [:phylo, :unit]
    @test diag(extract_Sigma(j; level = :unit).Sigma) ≈
        Float64.(_RPH_R.joint_grouped.sd_W) .^ 2 rtol = 1e-4
    # The same grouping with one residual SD per trait.
    t = _RPH.fit_joint_phylo_grouped_gaussian(Y, phy; species_id = s,
        terms = [GroupingTerm(:unit; mode = :indep)], unit = g, reml = true)
    _rph_against_R(t, _RPH_R.joint_per_trait)
    @test diag(extract_Sigma(t; level = :unit).Sigma) ≈
        Float64.(_RPH_R.joint_per_trait.sd_W) .^ 2 rtol = 1e-4
end

@testset "REML phylo: dense value for every mode, residual and grouping" begin
    rng = Xoshiro(2172)
    phy, C = _rph_tree(rng, 14)
    # 12 species with unbalanced repeats; tips 13 and 14 have no data.
    s = vcat(repeat(1:6; inner = 5), repeat(7:10; inner = 3), 11, 12)
    n, p = length(s), 3
    g = rand(rng, 1:6, n); g[1:6] .= 1:6
    u = cholesky(Symmetric(C)).L * randn(rng, 14, 2)
    Y = [0.9, -0.6, 0.5] * u[s, 1]' .+ [0.0, 0.5, 0.4] * u[s, 2]' .+
        0.6 .* randn(rng, p, 6)[:, g] .+ 0.6 .* randn(rng, p, n) .+ [1.0, -1.0, 0.0]
    Ym = Matrix{Union{Missing, Float64}}(Y)
    Ym[randperm(rng, p * n)[1:12]] .= missing
    x = randn(rng, n) .+ 20                                   # an uncentred covariate
    X = hcat(kron(ones(n), Matrix(1.0I, p, p)), kron(x, ones(p)))
    term = [GroupingTerm(:unit; mode = :indep)]
    for rank in (1, 2), mode in (:barelowrank, :explicitunique), residual in (:trait, :shared),
            grouped in (false, true), data in (Y, Ym)
        rank == 2 && mode === :explicitunique && continue     # redundant with 3 traits
        f = _rph_quiet() do
            grouped ?
                fit_gllvm(data; phylo = phy, phylo_rank = rank, phylo_mode = mode,
                    species_id = s, grouping = term, unit = g, residual_mode = residual,
                    X, reml = true) :
                fit_gllvm(data; phylo = phy, phylo_rank = rank, phylo_mode = mode,
                    species_id = s, residual_mode = residual, X, reml = true)
        end
        @test f isa GaussianREMLTermsFit && f.status in (:interior, :boundary)
        @test f.nobs == count(!ismissing, data)
        @test isempty(f.sigma_eps_trait) == (residual === :shared)
        @test isnan(f.sigma_eps) == (residual === :trait)
        dense = _rph_dense_fit(f, data, C, s; X, groupings = grouped ? [(:unit, g)] : [])
        @test f.reml_loglik ≈ dense atol = 1e-7
    end

    # The default is one residual SD per trait, and the estimate is a maximum of the dense
    # likelihood: no step in one coordinate raises it.
    f = fit_gllvm(Y; phylo = phy, species_id = s, reml = true)
    @test length(f.sigma_eps_trait) == p
    L, e = vec(f.Λ[1]), f.sigma_eps_trait
    D = kron(ones(n), Matrix(1.0I, p, p))
    value(L, e) = _rph_dense(vec(Y), D, _rph_V(C, s, L * L', e .^ 2))
    for k in 1:p, h in (-1e-3, 1e-3)
        step = h .* (1:p .== k)
        @test value(L .+ step, e) < f.reml_loglik
        @test value(L, e .+ step) < f.reml_loglik
    end
    @test extract_Sigma(f; level = :phy).Sigma == extract_Sigma(f; level = :phylo).Sigma
    @test extract_Sigma(f; level = :residual).Sigma == Diagonal(e .^ 2)
    @test occursin("by trait", sprint(show, f))
    @test size(confint(f)) == (p, 2) && size(vcov(f)) == (p, p)
    @test_throws ArgumentError extract_Sigma(f; level = :unit)

    # The formula route, and the direct fitters.
    @test _RPH.fit_precision_multivariate(Y, phy; species_id = s, reml = true).reml_loglik ==
        f.reml_loglik
    formula = gllvm(_RPH.@formula(y ~ 1), Y, (id = s,); phylo = phy, species_id = :id,
        reml = true)
    @test formula.reml_loglik ≈ f.reml_loglik atol = 1e-7

    # Phylogenetic signal.
    @test extract_phylo_signal(f).H2 ≈ ones(p)
    @test_throws ArgumentError extract_phylo_signal(f; species_level = :unit)
    other = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = s, grouping = term,
        unit = g, reml = true))
    @test isempty(other.species_terms)
    @test_throws ArgumentError extract_phylo_signal(other; species_level = :unit)
    same = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = s, grouping = term,
        unit = s, reml = true))
    @test same.species_terms == [:unit]
    signal = extract_phylo_signal(same; species_level = :unit)
    a = diag(extract_Sigma(same; level = :phylo).Sigma)
    b = diag(extract_Sigma(same; level = :unit).Sigma)
    @test signal.H2 ≈ a ./ (a .+ b)
    @test_throws ArgumentError extract_phylo_signal(same)

    # Readers of maximum likelihood fits refuse.
    for reader in (predict, _RPH.StatsAPI.fitted, _RPH.StatsAPI.residuals, coef_table,
            _RPH.precision_multivariate_intervals, _RPH.joint_phylo_grouped_intervals,
            bootstrap_Sigma_r)
        @test_throws ArgumentError reader(f)
    end
    @test_throws ArgumentError predict(f, Y)
    @test_throws ArgumentError coef_table(f, Y)
    api = _RPH.StatsAPI
    for reader in (_RPH.bootstrap_Sigma, _RPH.profile_ci, _RPH.simulate, _RPH.extract_latent_scores,
            api.coeftable, _RPH.bootstrap_ci, _RPH.profile_ci_phylo_signal,
            _RPH.profile_phylo_signal, _RPH.profile_ci_total_variance, _RPH.profile_targets,
            _RPH.tmbprofile_wrapper, _RPH.phylo_signal_wald_ci, _RPH.correlation_wald_ci,
            _RPH.communality_wald_ci, _RPH.confint_inspect, _RPH.extract_communality,
            _RPH.extract_correlations, _RPH.extract_proportions)
        @test_throws "is not available for a REML fit" reader(f)
    end
    for reader in (api.bic, api.loglikelihood, api.nobs, api.stderror, api.vcov, api.confint,
            api.coeftable, summary, _RPH.bootstrap_ci, _RPH.confint_inspect,
            _RPH.extract_latent_scores, _RPH.simulate)
        @test_throws "is not available for a REML fit" reader(f, Y)
    end
    @test_throws "is not available for a REML fit" api.bic(f, 36)
    @test_throws "Read reml_loglik" api.deviance(f)
    @test_throws "Read reml_loglik" api.deviance(f, Y)
    @test isfinite(api.bic(f)) && api.nobs(f) > 0

    # A boundary names the trait whose residual variance is (numerically) zero: one observation
    # per species and a trait that is all tree.
    for k in 1:3
        small = Xoshiro(2)
        phy2, C2 = _rph_tree(small, 14)
        u2 = cholesky(Symmetric(C2)).L * randn(small, 14, 2)
        load = [0.9, -0.6, 0.5]
        Z = circshift(load, k - 2) * u2[1:12, 1]' .+ 0.6 .* randn(small, 3, 12)
        Z[k, :] .= 3 .* u2[1:12, 1]
        b = _rph_quiet(() -> fit_gllvm(Z; phylo = phy2, species_id = collect(1:12), reml = true))
        @test b.status === :boundary && b.boundary == ["σ_eps at trait$k"]
        @test b.reml_loglik ≈ _rph_dense_fit(b, Z, C2, 1:12) atol = 1e-6
    end
    single = [findfirst(==(k), s) for k in 1:12]

    # Refusals.
    fit(; kw...) = fit_gllvm(Y; phylo = phy, species_id = s, kw...)
    @test_throws ArgumentError fit(; reml = true, start = zeros(3))
    @test_throws ArgumentError fit(; reml = true, g_tol = 1e-8)
    @test_throws ArgumentError fit(; algorithm = :lbfgs)
    @test_throws ArgumentError fit(; reml = true, phylo_rank = p + 1)
    @test_throws "fit_gllvm: species_id must map" fit_gllvm(Y; phylo = phy, species_id = s[1:3],
        reml = true)
    @test_throws "fit_gllvm has no keyword Σ_phy" fit(; reml = true, Σ_phy = C)
    @test_throws "fit_gllvm has no keyword foo" fit(; reml = true, grouping = term, unit = g, foo = 1)
    @test_throws ArgumentError fit(; reml = true, grouping = [GroupingTerm(:unit; mode = :dep)],
        unit = g)
    @test_throws ArgumentError fit(; reml = true, grouping = GroupingTerm[], unit = g)
    # One observation per species: a grouping by species cannot be told from the residual.
    @test_throws ArgumentError fit_gllvm(Y[:, single]; phylo = phy, species_id = collect(1:12),
        grouping = term, unit = collect(1:12), reml = true)
    # X with an effect per species leaves nothing for the tree.
    dummies = kron(Float64.(s .== (1:12)'), Matrix(1.0I, p, p))
    @test_throws ArgumentError fit(; reml = true, X = dummies)
    # Keywords are refused under the public name, not passed on or ignored.
    gaps = Matrix{Union{Missing, Float64}}(Y); gaps[1] = missing
    for Z in (Y, gaps)
        prec(; kw...) = _RPH.fit_precision_multivariate(Z, phy; species_id = s, reml = true, kw...)
        @test_throws "fit_precision_multivariate has no keyword terms" prec(; terms = term, unit = g)
        @test_throws "fit_precision_multivariate has no keyword unit" prec(; unit = g)
        @test_throws "fit_precision_multivariate has no keyword foo" prec(; foo = 1)
        joint(; kw...) = _RPH.fit_joint_phylo_grouped_gaussian(Z, phy; species_id = s, reml = true,
            kw...)
        for id in (:unit, :unit_obs, :cluster, :cluster2)
            @test_throws "group identifiers do not add random effects" joint(; terms = nothing,
                NamedTuple{(id,)}((g,))...)
        end
    end
    @test_throws "fit_joint_phylo_grouped_gaussian has no keyword foo" begin
        _RPH.fit_joint_phylo_grouped_gaussian(gaps, phy; species_id = s, reml = true, foo = 1)
    end
    @test_throws "fit_phylo_gaussian has no keyword foo" fit_phylo_gaussian(phy, collect(1.0:14);
        reml = true, foo = 1)
    @test_throws "gllvm: phylo and sources cannot be combined" gllvm(_RPH.@formula(y ~ 1), Y,
        (; z = ones(size(Y, 2))); phylo = phy, species_id = s, reml = true,
        sources = [GroupingTerm(:unit; mode = :indep)])
    # Maximum likelihood is untouched by reml = false.
    @test fit(; reml = false).loglik == fit().loglik
end

# A tree by its edges (child, parent, precision); parent 0 is the root, nodes 1:ntip are the tips.
function _rph_edges(edges, ntip)
    m = maximum(first, edges)
    Q = zeros(m, m)
    for (c, a, w) in edges
        Q[c, c] += w
        a == 0 && continue
        Q[a, a] += w; Q[c, a] -= w; Q[a, c] -= w
    end
    return _RPH.PrecisionPhy(findnz(sparse(Q))..., m, ntip, ["n$i" for i in 1:m],
        logdet(cholesky(Symmetric(Q))), 1.0, collect(1:ntip))
end

# The first L-BFGS start wanders off to where nothing can be computed (in one of the three units);
# the further starts still have to run. The fit failed with a log-likelihood of -Inf.
@testset "REML phylo: further starts after a first start without a point" begin
    Y = [-0.05791644222250727 -0.14363564931329897 -0.279729711751552
         -0.28574916534974626 -0.7092445088004059 -1.3807484185358192]
    phy = _rph_edges([(1, 8, 2.2914988240923186), (2, 0, 0.9266347874127892),
        (3, 7, 12.321637266776309), (4, 8, 0.6738127664471834), (5, 9, 1.49896112469935),
        (6, 7, 10.20514037280525), (7, 9, 3.3602372322877225), (8, 10, 8.866743240602325),
        (9, 10, 2.1431005889760093),
        (10, 0, 11.79191250218405 - 8.866743240602325 - 2.1431005889760093)], 6)
    for c in (1.0, 1e-4, 1e4)
        f = _rph_quiet(() -> _RPH.fit_precision_multivariate(c .* Y, phy; rank = 1,
            residual_mode = :shared, species_id = [3, 6, 1], reml = true, algorithm = :lbfgs))
        @test f.status === :interior
        @test f.reml_loglik + 4 * log(c) ≈ 15.012478836655 atol = 1e-6
    end
end

# Three columns: the restricted likelihood rises without limit as the residual SD goes to zero.
# One start ends at a finite local maximum; a lower one shows that there is no highest value.
@testset "REML phylo: a start that never stops falling" begin
    Y = [-0.06335383392673596 -1.3658287933138653 -0.11962448677533802
         2.2131886039352104 -1.4316318662211527 1.0850151106735846]
    phy = _rph_edges([(1, 0, 1.988745725678), (2, 5, 1.649056617213448),
        (3, 6, 19.582860158019862), (4, 5, 4.3997966553979895), (5, 6, 1.7619793556849945),
        (6, 0, 1.566419554632)], 4)
    for algorithm in (:ai_reml, :lbfgs)
        f = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, phylo_rank = 1, species_id = [1, 2, 3],
            residual_mode = :shared, grouping = [GroupingTerm(:unit; mode = :indep)],
            unit = [2, 1, 2], reml = true, algorithm))
        @test f.status === :no_maximum && !f.converged
        @test f.sigma_eps < 1e-3
    end
end

# One start ends 1.35 below the highest value found, at a point that passes for an interior
# maximum; the further starts of every tree model are what find it.
@testset "REML phylo: one start is not enough with many traits" begin
    rng = Xoshiro(519)
    phy, C = _rph_tree(rng, 8)
    u = cholesky(Symmetric(C)).L * randn(rng, 8)
    Y = [0.9, -0.6, 0.5] * u' .+ 0.6 .* randn(rng, 3, 8)
    f = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = collect(1:8), reml = true))
    @test f.reml_loglik ≈ -27.833519 atol = 1e-5
    @test f.reml_loglik ≈ _rph_dense_fit(f, Y, C, 1:8) atol = 1e-6
end

# ---- public fits against the dense calculation (value, score, Hessian, standard errors) ------

# The dense design of a tree fit, from its inputs: C between the species of the columns (column i
# is of species s[i]), `rank` loadings (and a variance per trait) for the tree, and a variance per
# trait for each grouping.
function _rph_design(Y, C, s; rank = 1, unique = false, groups = (), per_trait = true)
    p, n = size(Y)
    o = findall(!ismissing, vec(Y))
    trait, col = repeat(1:p, n)[o], repeat(1:n; inner = p)[o]
    W = _RGD.traitW(trait, p)
    terms = Any[_RGD.term("tree", s[col], W; C, K = rank)]
    unique && push!(terms, _RGD.term("tree diag", s[col], W; C, shape = :diag))
    append!(terms, [_RGD.term("grouping $k", g[col], W; shape = :diag)
        for (k, g) in enumerate(groups)])
    return _RGD.design(Float64[vec(Y)[i] for i in o], _RGD.indicators(trait, p), terms;
        resid = per_trait ? trait : ones(Int, length(o)))
end

# The parameters of the dense design at the estimates of a fit.
function _rph_theta(f, D)
    L = Matrix(qr(Matrix(f.Λ[1]')).R')                      # Λ Λᵀ = L Lᵀ, L lower-trapezoidal
    θ = _RGD.pack(L)
    isempty(f.ψ²[1]) || append!(θ, sqrt.(f.ψ²[1]))
    for S in f.Σ[2:end]
        append!(θ, sqrt.(diag(S)))
    end
    return append!(θ, log.(isempty(f.sigma_eps_trait) ? [f.sigma_eps] : f.sigma_eps_trait))
end

function _rph_check(f, D)
    θ = _rph_theta(f, D)
    @test length(θ) == _RGD.npar(D) && dof(f) == _RGD.npar(D) + size(D.X, 2)
    so = _RGD.second_order(θ, D)
    @test f.reml_loglik ≈ -_RGD.value(θ, D) atol = 1e-7
    # What a Newton step of the dense likelihood could still gain.
    e = eigen(Symmetric(so.hessian))
    @test sum(abs2.(e.vectors' * so.score) ./ max.(abs.(e.values), 1e-6)) / 2 < 1e-6
    V = cholesky(Symmetric(_RGD.covariance(θ, D)))
    P = Symmetric(D.X' * (V \ D.X))
    @test f.β ≈ P \ (D.X' * (V \ D.y)) rtol = 1e-6
    @test f.vcov_β ≈ inv(P) rtol = 1e-6
    f.status === :interior || return nothing
    # Standard errors of the covariances: observed information and the delta method.
    cov = inv(Symmetric(so.hessian))
    unique = !isempty(f.ψ²[1])
    p = length(f.β)
    for k in eachindex(f.Σ)
        Σ(x) = (S = _RGD.term_S(x, D); vec(k == 1 ? (unique ? S[1] + S[2] : S[1]) : S[k + unique]))
        J = ForwardDiff.jacobian(Σ, θ)
        se = reshape(sqrt.(max.(diag(J * cov * J'), 0)), p, p)
        k == 1 ? (@test f.se_Σ[k] ≈ se rtol = 1e-4) : (@test diag(f.se_Σ[k]) ≈ diag(se) rtol = 1e-4)
    end
    return nothing
end

# Data on p traits from loadings, a variance per trait on the tree and in each grouping, and a
# residual SD per trait.
function _rph_data(rng, C, s; p = 3, groups = ())
    U = cholesky(Symmetric(C)).U
    g = U' * randn(rng, size(C, 1), 1 + p)
    Y = [1.0, -0.6, 0.7, 0.5][1:p] * g[s, 1]' .+ 0.6 .* g[s, 2:end]' .+
        [0.4, 0.5, 0.6, 0.45][1:p] .* randn(rng, p, length(s)) .+ [1.0, -1.0, 0.0, 2.0][1:p]
    for h in groups
        Y .+= 0.7 .* randn(rng, p, maximum(h))[:, h]
    end
    return Y
end

# A comb tree of n tips: tip i and the comb below it join at internal node n + i - 1.
function _rph_comb(n)
    edges = Tuple{Int, Int, Float64}[(1, n + 1, 1.0), (2, n + 1, 1.3)]
    for i in 3:n
        push!(edges, (i, i == n ? 0 : n + i - 1, 1 / (0.4 + i / n)))
        push!(edges, (n + i - 2, i == n ? 0 : n + i - 1, 2.0))
    end
    phy = _rph_edges(edges, n)
    return phy, inv(Symmetric(Matrix(phy.Q)))[1:n, 1:n]
end

function _rph_pedigree_phy()
    raw = readdlm(_rph_file("ped.csv"), ','; header = true)[1]
    parent(v) = [s == "" ? missing : String(s) for s in v]
    ids = String.(raw[:, 1])
    A = Matrix(pedigree_to_A((id = ids, sire = parent(raw[:, 2]), dam = parent(raw[:, 3]))))
    Q = sparse(map(v -> abs(v) < 1e-9 ? 0.0 : v, inv(Symmetric(A))))
    # The first eight animals and every third one after them have no data and are no tips. The
    # tips are listed in reverse, so tip i is not node i.
    tips = reverse([i for i in 9:length(ids) if i % 3 != 0])
    I_, J_, V_ = findnz(Q)
    phy = _RPH.PrecisionPhy(I_, J_, V_, length(ids), length(tips), ids,
        logdet(cholesky(Symmetric(Q))), 1.0, tips)
    return phy, A[tips, tips]
end

@testset "REML phylo: public fits against the dense calculation" begin
    rng = Xoshiro(11)
    phy, C = _rph_tree(rng, 14)
    comb, Cc = _rph_comb(30)
    ped, Cp = _rph_pedigree_phy()
    reps(k, r) = repeat(1:k; inner = r)
    s = vcat(reps(6, 5), repeat(7:10; inner = 3), 11, 12)          # tips 13 and 14 have no data
    g = rand(rng, 1:6, length(s)); g[1:6] .= 1:6
    # (label, phy, C of the tips, species of the columns, rank, unique, grouping, per trait,
    #  share of missing cells)
    cases = [
        ("rank p - 1, grouping, missing cells", phy, C, s, 2, false, g, false, 0.15),
        ("rank p, shared residual", phy, C, reps(12, 4), 3, false, nothing, false, 0.0),
        ("rank p, per-trait residual", phy, C, reps(12, 4), 3, false, nothing, true, 0.0),
        ("unique and grouping", phy, C, s, 1, true, g, true, 0.15),
        # 100 columns of 6 species: past what the rotation takes, so the factor is used.
        ("many columns, shared", phy, C, vcat(reps(6, 16), 1:4), 1, false, nothing, false, 0.0),
        ("many columns, per trait", phy, C, vcat(reps(6, 16), 1:4), 1, true, nothing, true, 0.0),
        # Whole columns without data, all of species 5 among them.
        ("columns without data", phy, C, reps(12, 4), 1, false, nothing, false, 0.0),
        ("comb tree", comb, Cc, vcat(1:30, 1:3:30), 1, false, nothing, true, 0.0),
        ("pedigree, unobserved ancestors", ped, Cp, vcat(reps(size(Cp, 1), 2), 1:5), 1, false,
            nothing, true, 0.0),
    ]
    interior = 0
    for (label, tree, Ct, sp, rank, uniq, group, per_trait, gaps) in cases
        @testset "$label" begin
            r = Xoshiro(length(label))
            groups = group === nothing ? () : (group,)
            Y = Matrix{Union{Missing, Float64}}(_rph_data(r, Ct, sp; groups))
            gaps > 0 && (Y[randperm(r, length(Y))[1:round(Int, gaps * length(Y))]] .= missing)
            label == "columns without data" && (Y[:, [3, 17, 18, 19, 20]] .= missing)
            kw = (; species_id = sp, phylo_rank = rank, reml = true,
                phylo_mode = uniq ? :explicitunique : :barelowrank,
                residual_mode = per_trait ? :trait : :shared)
            group === nothing || (kw = (; kw..., unit = group,
                grouping = [GroupingTerm(:unit; mode = :indep)]))
            fit(; more...) = _rph_quiet(() -> fit_gllvm(Y; phylo = tree, kw..., more...))
            f = fit()
            @test f.status in (:interior, :boundary)
            _rph_check(f, _rph_design(Y, Ct, sp; rank, unique = uniq, groups, per_trait))
            @test f.reml_loglik >= fit(; algorithm = :lbfgs).reml_loglik - 1e-6
            interior += f.status === :interior
        end
    end
    @test interior >= 6                                   # so that standard errors are compared
end

@testset "REML phylo: units, masks and names" begin
    rng = Xoshiro(23)
    phy, C = _rph_tree(rng, 14)
    s = repeat(1:12; inner = 4)
    g = rand(rng, 1:6, 48); g[1:6] .= 1:6
    Y = Matrix{Union{Missing, Float64}}(_rph_data(rng, C, s; groups = (g,)))
    gaps = randperm(rng, length(Y))[1:15]
    Y[gaps] .= missing
    fit(Y; kw...) = _rph_quiet(() -> _RPH.fit_joint_phylo_grouped_gaussian(Y, phy; species_id = s,
        phylo_mode = :explicitunique, terms = [GroupingTerm(:unit; mode = :indep)], unit = g,
        reml = true, kw...))
    base = fit(Y)
    @test base.status === :interior
    _rph_check(base, _rph_design(Y, C, s; unique = true, groups = (g,)))
    count_(t) = count(!ismissing, Y[t, :]) - 1             # observations less the trait's mean
    for (traits, c) in ((1:3, 1e4), (1:3, 1e-4), (2:2, 1e4), (2:2, 1e-4))
        d = ones(3); d[traits] .= c
        f = fit(d .* Y)
        @test f.status === :interior
        @test f.reml_loglik + sum(count_(t) * log(c) for t in traits) ≈ base.reml_loglik atol = 1e-6
        @test f.β ≈ d .* base.β rtol = 1e-5
        @test f.sigma_eps_trait ≈ d .* base.sigma_eps_trait rtol = 1e-5
        for k in 1:2
            @test f.Σ[k] ≈ d .* base.Σ[k] .* d' rtol = 1e-4
            @test diag(f.se_Σ[k]) ≈ d .^ 2 .* diag(base.se_Σ[k]) rtol = 1e-4
        end
    end

    # A mask is the same as missing cells, and coefficient names are kept.
    Z = Float64.(coalesce.(Y, 99.0))
    mask = .!ismissing.(Y)
    for fitter in (_RPH.fit_precision_multivariate, _RPH.fit_joint_phylo_grouped_gaussian)
        more = fitter === _RPH.fit_precision_multivariate ? (;) :
            (; terms = [GroupingTerm(:unit; mode = :indep)], unit = g)
        run(Y; kw...) = _rph_quiet(() -> fitter(Y, phy; species_id = s, reml = true, more...,
            kw...))
        a, b = run(Y), run(Z; mask)
        @test b.reml_loglik == a.reml_loglik && b.nobs == length(Y) - 15
        named = run(Y; coefficient_names = ["u", "v", "w"])
        @test named.coefnames == ["u", "v", "w"] && a.coefnames != named.coefnames
        @test_throws ArgumentError run(Y; iterations = 0)
    end

    # A trait observed once leaves its residual variance and loading free: refused, as the
    # dense likelihood cannot tell them apart either.
    once = copy(Y)
    once[3, :] .= missing
    once[3, 5] = 1.0
    @test _RGD.visible(_rph_design(once, C, s)).nullity > 0
    @test _RGD.visible(_rph_design(Y, C, s)).nullity == 0
    @test_throws "phylo" _rph_quiet(() -> fit_gllvm(once; phylo = phy, species_id = s,
        reml = true))
end

@testset "REML phylo: loadings and variances at zero" begin
    rng = Xoshiro(23)
    phy, C = _rph_tree(rng, 14)
    s = repeat(1:12; inner = 3)
    # No tree signal: the loadings are zero, and what is left is a mean and a variance per trait.
    Y = [0.7, 1.1, 0.4] .* randn(rng, 3, 36) .+ [1.0, 2.0, 3.0]
    f = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = s, reml = true))
    @test f.status === :boundary && iszero(f.Σ[1])
    @test f.boundary == ["Λ[phylo] (rank 0 of 1)"]
    e² = vec(var(Y; dims = 2))
    @test f.sigma_eps_trait .^ 2 ≈ e² rtol = 1e-6
    @test f.reml_loglik ≈ -sum(35 * (log(2π * v) + 1) + log(36) for v in e²) / 2 atol = 1e-7
    _rph_check(f, _rph_design(Y, C, s))
end

@testset "REML phylo: tree and grouping, phylogenetic signal" begin
    rng = Xoshiro(31)
    phy, C = _rph_tree(rng, 14)
    s = repeat(1:12; inner = 4)
    # `unit` splits the columns as the species do, under other codes; `cluster` has as many
    # levels but another split.
    same = [13 - k for k in s]
    other = repeat(1:12, 4)
    g = rand(rng, 1:6, 48); g[1:6] .= 1:6
    Y = _rph_data(rng, C, s; groups = (same, g))
    terms = [GroupingTerm(:unit; mode = :indep), GroupingTerm(:cluster; mode = :indep)]
    f = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = s, grouping = terms, unit = same,
        cluster = g, reml = true))
    @test f.term_names == [:phylo, :unit, :cluster] && f.species_terms == [:unit]
    _rph_check(f, _rph_design(Y, C, s; groups = (same, g)))
    a = diag(extract_Sigma(f; level = :phylo).Sigma)
    u = diag(extract_Sigma(f; level = :unit).Sigma)
    signal = extract_phylo_signal(f; species_level = :unit)
    @test signal.H2 ≈ a ./ (a .+ u) && signal.Psi ≈ u ./ (a .+ u) && signal.V_eta ≈ a .+ u
    @test signal.trait == ["trait1", "trait2", "trait3"]
    @test_throws "same partition" extract_phylo_signal(f; species_level = :cluster)
    @test_throws ArgumentError extract_phylo_signal(f; species_level = :unit, ci = true)
    crossed = _rph_quiet(() -> fit_gllvm(Y; phylo = phy, species_id = s, unit = other,
        grouping = [GroupingTerm(:unit; mode = :indep)], reml = true))
    @test isempty(crossed.species_terms)
    @test_throws "this fit has none" extract_phylo_signal(crossed; species_level = :unit)
end
