# REML with a tree, pedigree or sparse precision between the columns of Y (issue #2172):
# fit_phylo_latent_gllvm, fit_gllvm(phylo = ...), gllvm(@formula; phylo = ...) and
# fit_joint_phylo_grouped_gaussian. The reference values are from gllvmTMB 0.9.3 with REML = TRUE;
# the dense restricted likelihood below is written without package code.
using GLLVModels, LinearAlgebra, SparseArrays, Random, Statistics, DelimitedFiles, Logging, Test

const _RPH = GLLVModels
const _RPH_DIR = joinpath(@__DIR__, "..", "fixtures", "reml_phylo_2172")
_rph_file(name) = joinpath(_RPH_DIR, name)
_rph_quiet(f) = with_logger(f, NullLogger())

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

    for (kw, value) in (((; tree), -230.344431193), ((; tree, d = 2), -222.667921301),
            ((; tree, X = Xx), -192.329753729), ((; vcv = A, tip_labels = tips), -230.344431237),
            ((; A, tip_labels = tips), -230.344431237),
            ((; Ainv = inv(Symmetric(A)), tip_labels = tips), -230.344431237))
        f = fit(; kw...)
        @test f isa GaussianREMLTermsFit
        @test f.model === :phylo && f.converged
        @test f.reml_loglik ≈ value atol = 2e-7
        @test fit(; kw..., algorithm = :lbfgs).reml_loglik ≈ f.reml_loglik atol = 1e-6
    end
    # R stopped 3.7e-4 below at this boundary, so the comparison is one-sided there.
    u = fit(; tree, unique = true)
    @test u.status === :boundary && u.boundary == ["ψ²[phylo] at trait3"]
    @test u.reml_loglik >= -224.667824016
    @test u.reml_loglik ≈ -224.667456204 atol = 2e-7

    Ym = Matrix{Union{Missing, Float64}}(Y)
    Ym[[2, 7, 11, 40]] .= missing
    m = fit(Ym; tree)
    @test m.reml_loglik ≈ -225.959050342 atol = 2e-7
    @test m.nobs == length(Y) - 4
    @test fit(Ym; vcv = A, tip_labels = tips).reml_loglik ≈ m.reml_loglik atol = 1e-6
    # Declared species without data are integrated out.
    @test fit(; tree, species_levels = tips).reml_loglik ≈ -230.344431193 atol = 2e-7
    keyword = fit_phylo_latent_keyword(Y, species, phylo_latent(:species); tree, reml = true)
    @test keyword.reml_loglik ≈ -230.344431193 atol = 2e-7
    # The quoted-formula route is the same model with C as given (no ridge) and an extra term
    # that is zero here only if the data say so; it must stay available.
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
    @test f.reml_loglik ≈ -164.111480486 atol = 1e-6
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
    @test g.reml_loglik ≈ -164.111480486 atol = 1e-6
    @test g.reml_loglik ≈ _rph_dense_fit(g, Y, Matrix(A), at) atol = 1e-7
end

@testset "REML phylo: gllvmTMB values, precision routes" begin
    Y = permutedims(readdlm(_rph_file("joint_Y.tsv"), '\t', Float64))
    A = readdlm(_rph_file("joint_A.tsv"), '\t', Float64)
    index = readdlm(_rph_file("joint_idx.tsv"), '\t', Int)
    s, g = index[:, 1], index[:, 2]
    n = size(A, 1)
    Q = Matrix(inv(Symmetric(A)))
    phy = _RPH.PrecisionPhy(repeat(1:n, n), repeat(1:n; inner = n), vec(Q), n, n,
        ["s$i" for i in 1:n], -logdet(cholesky(Symmetric(A))), 1.0, collect(1:n))
    f = _RPH.fit_precision_multivariate(Y, phy; species_id = s, residual_mode = :shared,
        reml = true)
    @test f.reml_loglik ≈ -319.684640443 atol = 1e-6
    j = _RPH.fit_joint_phylo_grouped_gaussian(Y, phy; species_id = s, residual_mode = :shared,
        terms = [GroupingTerm(:unit; mode = :indep)], unit = g, reml = true)
    @test j.reml_loglik ≈ -237.697817329 atol = 1e-6
    @test j.term_names == [:phylo, :unit]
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

    # A boundary names the trait whose residual variance is (numerically) zero: one observation
    # per species and a trait that is all tree.
    small = Xoshiro(2)
    phy2, C2 = _rph_tree(small, 14)
    u2 = cholesky(Symmetric(C2)).L * randn(small, 14, 2)
    Z = [0.9, -0.6, 0.5] * u2[1:12, 1]' .+ 0.6 .* randn(small, 3, 12)
    Z[2, :] .= 3 .* u2[1:12, 1]
    b = _rph_quiet(() -> fit_gllvm(Z; phylo = phy2, species_id = collect(1:12), reml = true))
    @test b.status === :boundary && b.boundary == ["σ_eps at trait2"]
    @test b.reml_loglik ≈ _rph_dense_fit(b, Z, C2, 1:12) atol = 1e-6
    single = [findfirst(==(k), s) for k in 1:12]

    # Refusals.
    fit(; kw...) = fit_gllvm(Y; phylo = phy, species_id = s, kw...)
    @test_throws ArgumentError fit(; reml = true, start = zeros(3))
    @test_throws ArgumentError fit(; reml = true, g_tol = 1e-8)
    @test_throws ArgumentError fit(; algorithm = :lbfgs)
    @test_throws ArgumentError fit(; reml = true, phylo_rank = p + 1)
    @test_throws ArgumentError fit_gllvm(Y; phylo = phy, species_id = s[1:3], reml = true)
    @test_throws ArgumentError fit(; reml = true, grouping = [GroupingTerm(:unit; mode = :dep)],
        unit = g)
    @test_throws ArgumentError fit(; reml = true, grouping = GroupingTerm[], unit = g)
    # One observation per species: a grouping by species cannot be told from the residual.
    @test_throws ArgumentError fit_gllvm(Y[:, single]; phylo = phy, species_id = collect(1:12),
        grouping = term, unit = collect(1:12), reml = true)
    # X with an effect per species leaves nothing for the tree.
    dummies = kron(Float64.(s .== (1:12)'), Matrix(1.0I, p, p))
    @test_throws ArgumentError fit(; reml = true, X = dummies)
    # Maximum likelihood is untouched by reml = false.
    @test fit(; reml = false).loglik == fit().loglik
end
