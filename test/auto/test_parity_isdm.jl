# Numeric parity for scorecard row ext_isdm (2026-12-16, NOT_RUN; refs #1649).
#
# gllvmTMB P1 admits two integrated laws that share one intensity λ = exp(η),
# with η = x'b + log(effort) + latent contribution:
#   abundance   Y ~ Poisson(λ)
#   presence    Y ~ Bernoulli(1 - exp(-λ))   (binomial cloglog, one trial)
# At K = 0 the Laplace marginal is that sum exactly. NegBinomial2 stays
# refused: the P1 door does not admit a dispersion family.
using Test, GLLVModels, Distributions, ForwardDiff, LinearAlgebra, Random, Statistics

const _CLOGLOG = (Binomial(), CLogLogLink())
const _BERN_CLOGLOG = (Bernoulli(), CLogLogLink())

_logfact(y) = y <= 1 ? 0.0 : sum(log(k) for k in 2:Int(y))

function _ref_row(fid, y, η)
    λ = exp(η)
    return fid == 2 ? y * log(λ) - λ - _logfact(y) : (y == 0 ? -λ : log(-expm1(-λ)))
end

_ref_sum(fid, y, η) = sum(_ref_row(fid[i], y[i], η[i]) for i in eachindex(y))

function _empty_cols()
    return (site = String[], trait = String[], isdm_source = String[],
            env = Float64[], effort = Float64[], log_effort = Float64[],
            access = Union{Missing, Float64}[], src_abund = Float64[],
            src_lit = Float64[], value = Float64[])
end

function _push_row!(d, site, sp, src, env, effort, access, y)
    push!(d.site, site); push!(d.trait, sp); push!(d.isdm_source, src)
    push!(d.env, env); push!(d.effort, effort); push!(d.log_effort, log(effort))
    push!(d.access, access)
    push!(d.src_abund, src == "abundance" ? 1.0 : 0.0)
    push!(d.src_lit, src == "literature" ? 1.0 : 0.0)
    push!(d.value, y)
    return d
end

_frame(d) = (; (k => v for (k, v) in pairs(d))...)

# Hand linear predictor: shared intercept and env slope, abundance-only
# thinning `γ` and access slope `δ`, plus log(effort). `missing` access on a
# non-abundance row contributes nothing.
function _hand_eta(d, α, β, γ, δ)
    η = similar(d.env)
    for i in eachindex(η)
        j = d.trait[i] == "sp1" ? 1 : 2
        extra = 0.0
        if d.isdm_source[i] == "abundance"
            extra = γ[j]
            δ == 0 || (extra += δ * d.access[i])
        end
        η[i] = α[j] + β[j] * d.env[i] + extra + log(d.effort[i])
    end
    return η
end

function _b_named(names, known::Dict{String, Float64})
    for k in keys(known)
        k in names || error("design is missing `$k`; columns are $(names)")
    end
    b = zeros(length(names))
    for (j, nm) in enumerate(names)
        haskey(known, nm) || error("unexpected design column `$nm`; columns are $(names)")
        b[j] = known[nm]
    end
    return b
end

function _known_coefs(names, α, β; γ = nothing, δ = nothing)
    known = Dict(
        "traitsp1" => α[1], "traitsp2" => α[2],
        "traitsp1:env" => β[1], "traitsp2:env" => β[2],
    )
    if γ !== nothing
        known["traitsp1:src_abund"] = γ[1]
        known["traitsp2:src_abund"] = γ[2]
    end
    δ === nothing || (known["isdm_source:abundance:access"] = δ)
    return _b_named(names, known)
end

function _simulate_y(tab, η; seed::Integer)
    rng = MersenneTwister(seed)
    y = similar(η)
    for i in eachindex(η)
        λ = exp(η[i])
        if tab.fid[i] == 2
            y[i] = Float64(rand(rng, Poisson(λ)))
        else
            y[i] = rand(rng) < -expm1(-λ) ? 1.0 : 0.0
        end
    end
    return y
end

function _refit_table(formula, data, family, y)
    dat = merge(data, (value = y,))
    tab = isdm_table(formula, dat; family = family, trait = :trait, unit = :site)
    return dat, tab
end

function _wald_se(tab, b)
    nll(bb) = -isdm_marginal_loglik_laplace(tab, zeros(length(tab.trait_levels), 0), bb)
    H = ForwardDiff.hessian(nll, b)
    se = sqrt.(diag(inv(Symmetric(H))))
    return H, se
end

const _SHARED = :(value ~ 0 + trait + trait & env + offset(log_effort))
const _THIN = :(value ~ 0 + trait + trait & env + trait & src_abund + offset(log_effort))
const _LATENT = :(value ~ 0 + trait + trait & env + offset(log_effort) +
                  latent(0 + trait | site, d = 1, unique = FALSE))

function _sites(nsite; sources, seed = 1, α = (-0.25, 0.15), β = (0.40, -0.30),
                γ = (0.0, 0.0), δ = 0.0, access_on_abundance = false)
    rng = MersenneTwister(seed)
    d = _empty_cols()
    for s in 1:nsite, sp in ("sp1", "sp2"), src in sources
        env = -1.0 + 2.0 * (s - 1) / max(nsite - 1, 1) + 0.05 * randn(rng)
        effort = src == "presence" ? (0.45 + 0.08 * ((s + (sp == "sp2")) % 4)) :
                 src == "literature" ? (1.1 + 0.15 * (s % 3)) :
                 (0.9 + 0.12 * (s % 5))
        access = src == "abundance" && access_on_abundance ? 0.5 * randn(rng) : missing
        _push_row!(d, "s$s", sp, src, env, effort, access, 0.0)
    end
    return _frame(d), α, β, γ, δ
end

@testset "ext_isdm numeric parity" begin

@testset "declarations: Bernoulli cloglog, NB2 refused, no MethodError" begin
    pois = isdm_sources(abundance = Poisson(), presence = _CLOGLOG)
    bern = isdm_sources(abundance = Poisson(), presence = _BERN_CLOGLOG)
    pair = isdm_sources(:abundance => Poisson(), :presence => (Bernoulli() => CLogLogLink()))
    @test pois isa IsdmSources && bern isa IsdmSources && pair isa IsdmSources
    @test bern.names == [:abundance, :presence]
    @test bern.fid == pois.fid == pair.fid == [2, 1]
    @test bern.lid == pois.lid == pair.lid == [0, 2]
    @test bern.families[2] isa Binomial && bern.links[2] isa CLogLogLink
    @test bern.families[1] isa Poisson && bern.links[1] isa LogLink
    wrapped = isdm_source(_BERN_CLOGLOG; observation = :(~ 0 + access))
    @test wrapped.family isa Binomial && wrapped.link isa CLogLogLink
    bare = isdm_source(Bernoulli(); observation = :(~ access))
    @test bare.family isa Binomial && bare.link isa LogitLink
    @test_throws ArgumentError isdm_sources(abundance = Poisson(), presence = Bernoulli())
    @test_throws ArgumentError isdm_sources(abundance = Poisson(), presence = Binomial())
    @test_throws ArgumentError isdm_sources(abundance = Poisson(), presence = (Binomial(), LogitLink()))
    @test_throws ArgumentError isdm_sources(abundance = Poisson(), presence = (Binomial(), ProbitLink()))
    # NB2 (NegativeBinomial, log link) is a dispersion family. P1 does not admit it.
    @test_throws ArgumentError isdm_sources(abundance = NegativeBinomial(), presence = _CLOGLOG)
    @test_throws ArgumentError isdm_sources(abundance = Poisson(),
                                           literature = (NegativeBinomial(), LogLink()),
                                           presence = _BERN_CLOGLOG)
    @test_throws ArgumentError isdm_sources(abundance = Poisson(), presence = TDist(4))
    @test_throws ArgumentError isdm_source(TDist(4); observation = :(~ access))
    @test_throws ArgumentError isdm_sources(abundance = Poisson())
    @test_throws ArgumentError isdm_sources(Poisson(), _CLOGLOG)
    @test_throws ArgumentError isdm_sources(:abundance => Poisson(), :abundance => _CLOGLOG)
    @test_throws ArgumentError isdm_sources(presence = _BERN_CLOGLOG, survey = _CLOGLOG)
    three = isdm_sources(abundance = Poisson(), literature = Poisson(), presence = _BERN_CLOGLOG)
    @test three.fid == [2, 2, 1] && three.lid == [0, 0, 2]
    # A probability inside the marker is not used (news/isdm-bernoulli-cloglog-2071.md).
    prob = isdm_sources(abundance = Poisson(), presence = (Bernoulli(0.3), CLogLogLink()))
    @test prob.fid == pois.fid && prob.lid == pois.lid
    @test prob.families[2] == pois.families[2] == Binomial()
end

@testset "shared intensity: effort scales λ, cloglog pairs with Poisson" begin
    data0, α, β, _, _ = _sites(64; sources = ("abundance", "presence"), seed = 1649)
    fam = isdm_sources(abundance = Poisson(), presence = _BERN_CLOGLOG)
    tab0 = isdm_table(_SHARED, data0; family = fam, trait = :trait, unit = :site)
    @test tab0 isa IsdmTable && tab0.admitted && tab0.K == 0 && !tab0.unique
    @test length(tab0.trait_levels) == 2 && length(tab0.unit_levels) == 64
    @test length(tab0.y) == 64 * 2 * 2
    @test tab0.X_names == ["traitsp1", "traitsp2", "traitsp1:env", "traitsp2:env"]
    btrue = _known_coefs(tab0.X_names, α, β)
    η = tab0.X * btrue .+ tab0.offset
    @test η ≈ _hand_eta(data0, α, β, (0.0, 0.0), 0.0) atol = 1e-12
    @test tab0.offset ≈ log.(data0.effort) atol = 1e-12
    # λ = effort * exp(x'b), not exp(x'b + effort) and not effort * x'b.
    eco = tab0.X * btrue
    @test exp.(η) ≈ data0.effort .* exp.(eco) rtol = 1e-12
    abund = tab0.fid .== 2
    pres = tab0.fid .== 1
    @test all(tab0.lid[pres] .== 2) && all(tab0.lid[abund] .== 0)
    @test all(tab0.source_id[abund] .== 1) && all(tab0.source_id[pres] .== 2)
    @test count(abund) == count(pres) == 128
    for i in findall(pres)
        λ = exp(η[i])
        @test -expm1(-exp(η[i])) ≈ 1 - exp(-λ) atol = 1e-12
    end
    y = _simulate_y(tab0, η; seed = 164901)
    data, tab = _refit_table(_SHARED, data0, fam, y)
    @test tab.X == tab0.X && tab.offset == tab0.offset && tab.fid == tab0.fid
    ref = _ref_sum(tab.fid, tab.y, η)
    @test isdm_marginal_loglik_laplace(tab, zeros(2, 0), btrue) ≈ ref atol = 1e-9
    # The same rows at a non-zero loading are a Laplace marginal, not the sum.
    Λ = [0.45, -0.35]
    ll_load = isdm_marginal_loglik_laplace(tab, reshape(Λ, :, 1), btrue)
    @test isfinite(ll_load) && abs(ll_load - ref) > 1e-3
    fit = fit_isdm_gllvm(tab; g_tol = 1e-8, iterations = 400)
    @test fit isa IsdmFit && fit.converged && all(fit.cell_converged)
    @test all(isfinite, fit.b_fix) && all(isfinite, fit.loglik)
    ηhat = tab.X * fit.b_fix .+ tab.offset
    @test fit.eta ≈ ηhat atol = 1e-10
    @test fit.loglik ≈ _ref_sum(tab.fid, tab.y, ηhat) atol = 1e-8
    @test fit.loglik ≈ isdm_marginal_loglik_laplace(tab, zeros(2, 0), fit.b_fix) atol = 1e-9
    @test loglikelihood(fit) == fit.loglik && coef(fit) == fit.b_fix && nobs(fit) == length(fit.eta)
    @test fit.loglik + 1e-6 >= ref
    H, se = _wald_se(tab, fit.b_fix)
    zscore = abs.(fit.b_fix .- btrue) ./ se
    @test all(z -> z <= 4, zscore)
    gpkg = GLLVModels.isdm_laplace_grad(tab, fit.b_fix)
    gref = ForwardDiff.gradient(b -> _ref_sum(tab.fid, tab.y, tab.X * b .+ tab.offset), fit.b_fix)
    @test gpkg !== nothing
    gpkg === nothing || @test gpkg ≈ gref atol = 1e-6
    @test norm(gpkg) <= 1e-5
    @test all(>(1e-8), eigvals(Symmetric(H)))
    @test all(isfinite, se) && all(>(0), se)
    half = 1.959963984540054 .* se
    @test all(isfinite, fit.b_fix .- half) && all(isfinite, fit.b_fix .+ half)
    linkp = predict(fit; type = :link)
    resp = predict(fit; type = :response)
    @test linkp.est ≈ fit.eta atol = 1e-12
    @test resp.est[abund] ≈ exp.(fit.eta[abund]) rtol = 1e-12
    @test resp.est[pres] ≈ -expm1.(-exp.(fit.eta[pres])) atol = 1e-12
    @test all(0 .<= resp.est[pres] .<= 1) && all(resp.est[abund] .> 0)
    @test fitted(fit).est ≈ resp.est atol = 1e-12
    @test fitted(fit; type = :link).est ≈ fit.eta atol = 1e-12
    resid = tab.y .- resp.est
    @test all(isfinite, resid) && std(resid) > 0
    # Effort-free relative intensity: zeroing the offset moves the link by -log(effort).
    nd0 = merge(data, (log_effort = zeros(length(data.value)),))
    @test predict(fit; newdata = data).est .- predict(fit; newdata = nd0).est ≈ data.log_effort atol = 1e-10
    @test_throws ArgumentError predict(fit; se_fit = true)
    @test predict(fit; re_form = :zero).est ≈ tab.X * fit.b_fix .+ tab.offset atol = 1e-12
end

@testset "source-specific thinning, intercept and observation covariate" begin
    α = (-0.20, 0.10); β = (0.35, -0.25); γ = (-0.55, -0.40); δ = 0.45
    data0, _, _, _, _ = _sites(72; sources = ("abundance", "presence"), seed = 1650,
                               α = α, β = β, γ = γ, δ = δ, access_on_abundance = true)
    fam = isdm_sources(
        abundance = isdm_source(Poisson(); observation = :(~ 0 + access)),
        presence = _BERN_CLOGLOG)
    tab0 = isdm_table(_THIN, data0; family = fam, trait = :trait, unit = :site)
    @test tab0.admitted
    btrue = _known_coefs(tab0.X_names, α, β; γ = γ, δ = δ)
    η = tab0.X * btrue .+ tab0.offset
    @test η ≈ _hand_eta(data0, α, β, γ, δ) atol = 1e-12
    abund = [s == "abundance" for s in data0.isdm_source]
    pres = .!abund
    j_acc = findfirst(==("isdm_source:abundance:access"), tab0.X_names)
    @test j_acc !== nothing
    @test all(tab0.X[pres, j_acc] .== 0)
    @test tab0.X[abund, j_acc] ≈ data0.access[abund]
    for sp in ("sp1", "sp2")
        j = findfirst(==("trait$(sp):src_abund"), tab0.X_names)
        rows = data0.trait .== sp
        @test tab0.X[rows .& abund, j] ≈ ones(count(rows .& abund))
        @test all(tab0.X[rows .& pres, j] .== 0)
        je = findfirst(==("trait$(sp):env"), tab0.X_names)
        @test any(tab0.X[abund, je] .!= 0) && any(tab0.X[pres, je] .!= 0)
    end
    # Shared trait intercepts load on every source; thinning does not.
    @test all(tab0.X[:, findfirst(==("traitsp1"), tab0.X_names)][data0.trait .== "sp1"] .== 1)
    y = _simulate_y(tab0, η; seed = 165001)
    data, tab = _refit_table(_THIN, data0, fam, y)
    ref = _ref_sum(tab.fid, tab.y, η)
    @test isdm_marginal_loglik_laplace(tab, zeros(2, 0), btrue) ≈ ref atol = 1e-9
    fit = fit_isdm_gllvm(tab; g_tol = 1e-8, iterations = 500)
    @test fit.converged && all(isfinite, fit.b_fix)
    ηhat = tab.X * fit.b_fix .+ tab.offset
    @test fit.loglik ≈ _ref_sum(tab.fid, tab.y, ηhat) atol = 1e-8
    @test fit.loglik + 1e-6 >= ref
    H, se = _wald_se(tab, fit.b_fix)
    zscore = abs.(fit.b_fix .- btrue) ./ se
    @test all(z -> z <= 4, zscore)
    resp = fitted(fit).est
    @test resp ≈ [tab.fid[i] == 2 ? exp(fit.eta[i]) : -expm1(-exp(fit.eta[i])) for i in eachindex(fit.eta)] atol = 1e-10
    @test all(isfinite, tab.y .- resp)
    @test all(>(1e-8), eigvals(Symmetric(H))) && all(isfinite, se) && all(>(0), se)
end

@testset "three sources and unbalanced visits" begin
    data0, α, β, _, _ = _sites(36; sources = ("abundance", "literature", "presence"), seed = 1651)
    fam = isdm_sources(abundance = Poisson(), literature = Poisson(), presence = _CLOGLOG)
    tab0 = isdm_table(_SHARED, data0; family = fam, trait = :trait, unit = :site)
    @test tab0.admitted && sort(unique(tab0.fid)) == [1, 2]
    @test count(==(1), tab0.fid) == 72 && count(==(2), tab0.fid) == 144
    btrue = _known_coefs(tab0.X_names, α, β)
    η = tab0.X * btrue .+ tab0.offset
    @test η ≈ _hand_eta(data0, α, β, (0.0, 0.0), 0.0) atol = 1e-12
    @test exp.(η) ≈ data0.effort .* exp.(tab0.X * btrue) rtol = 1e-12
    y = _simulate_y(tab0, η; seed = 165101)
    _, tab = _refit_table(_SHARED, data0, fam, y)
    @test isdm_marginal_loglik_laplace(tab, zeros(2, 0), btrue) ≈
          _ref_sum(tab.fid, tab.y, η) atol = 1e-9
    fit = fit_isdm_gllvm(tab; g_tol = 1e-7, iterations = 400)
    @test fit.converged
    @test fit.loglik ≈ _ref_sum(tab.fid, tab.y, tab.X * fit.b_fix .+ tab.offset) atol = 1e-8

    # An extra abundance visit on site 1 is allowed: every trait still carries
    # every source. The likelihood stays the sum of the row densities.
    extra = _empty_cols()
    for sp in ("sp1", "sp2")
        _push_row!(extra, "s1", sp, "abundance", 0.2, 1.4, missing, 0.0)
    end
    both = _frame((; (k => vcat(getfield(data0, k), getfield(extra, k)) for k in keys(data0))...))
    tab_u = isdm_table(_SHARED, both; family = fam, trait = :trait, unit = :site)
    @test tab_u.admitted && length(tab_u.y) == length(data0.value) + 2
    @test count(i -> tab_u.unit_levels[tab_u.unit_id[i]] == "s1", eachindex(tab_u.y)) == 8
    bu = _known_coefs(tab_u.X_names, α, β)
    ηu = tab_u.X * bu .+ tab_u.offset
    yu = _simulate_y(tab_u, ηu; seed = 165102)
    _, tab_us = _refit_table(_SHARED, both, fam, yu)
    @test isdm_marginal_loglik_laplace(tab_us, zeros(2, 0), bu) ≈
          _ref_sum(tab_us.fid, tab_us.y, ηu) atol = 1e-9
end

@testset "K = 1 latent: Λ = 0 is the independent sum" begin
    data0, α, β, _, _ = _sites(20; sources = ("abundance", "presence"), seed = 1652)
    fam = isdm_sources(abundance = Poisson(), presence = _BERN_CLOGLOG)
    tab0 = isdm_table(_LATENT, data0; family = fam, trait = :trait, unit = :site)
    @test tab0.K == 1 && !tab0.unique && tab0.admitted
    btrue = _known_coefs(tab0.X_names, α, β)
    Λ = [0.55, -0.40]
    rng = MersenneTwister(165201)
    z = randn(rng, length(tab0.unit_levels))
    η = tab0.X * btrue .+ tab0.offset
    for i in eachindex(η)
        η[i] += Λ[tab0.trait_id[i]] * z[tab0.unit_id[i]]
    end
    y = _simulate_y(tab0, η; seed = 165202)
    _, tab = _refit_table(_LATENT, data0, fam, y)
    η_fixed = tab.X * btrue .+ tab.offset
    ll0 = isdm_marginal_loglik_laplace(tab, zeros(2, 1), btrue)
    @test ll0 ≈ _ref_sum(tab.fid, tab.y, η_fixed) atol = 1e-8
    llL = isdm_marginal_loglik_laplace(tab, reshape(Λ, :, 1), btrue)
    @test isfinite(llL) && abs(llL - ll0) > 1e-3
    fit = fit_isdm_gllvm(tab; g_tol = 1e-6, iterations = 400)
    @test fit.converged && size(fit.Λ) == (2, 1) && all(isfinite, fit.Λ)
    @test fit.loglik ≈ isdm_marginal_loglik_laplace(tab, fit.Λ, fit.b_fix) atol = 1e-8
    @test all(isfinite, fitted(fit).est) && all(isfinite, predict(fit).est)
end

@testset "validation: sites, species, effort, names" begin
    data0, _, _, _, _ = _sites(6; sources = ("abundance", "presence"), seed = 1)
    fam = isdm_sources(abundance = Poisson(), presence = _CLOGLOG)
    # Species sp2 has no presence rows, so sp1's family changes within the trait
    # and the contract is not admitted.
    keep = .!((data0.trait .== "sp2") .& (data0.isdm_source .== "presence"))
    dropped = _frame((; (k => getfield(data0, k)[keep] for k in keys(data0))...))
    msg = try
        isdm_table(_SHARED, dropped; family = fam, trait = :trait, unit = :site)
        ""
    catch e
        e isa ArgumentError ? e.msg : sprint(showerror, e)
    end
    @test startswith(msg, "Response family/link cannot currently vary across rows within a trait")
    mystery = merge(data0, (isdm_source = [i == 1 ? "mystery" : s for (i, s) in enumerate(data0.isdm_source)],))
    @test_throws ArgumentError isdm_table(_SHARED, mystery; family = fam, trait = :trait, unit = :site)
    nosrc = Base.structdiff(data0, NamedTuple{(:isdm_source,)})
    @test_throws ArgumentError isdm_table(_SHARED, nosrc; family = fam, trait = :trait, unit = :site)
    zero_e = merge(data0, (effort = [i == 3 ? 0.0 : e for (i, e) in enumerate(data0.effort)],))
    @test_throws ArgumentError isdm_table(
        :(value ~ 0 + trait + trait & env + offset(log(effort))), zero_e;
        family = fam, trait = :trait, unit = :site)
    neg_e = merge(data0, (effort = [i == 4 ? -1.5 : e for (i, e) in enumerate(data0.effort)],))
    neg_msg = try
        isdm_table(:(value ~ 0 + trait + trait & env + offset(log(effort))), neg_e;
                   family = fam, trait = :trait, unit = :site)
        ""
    catch e
        e isa ArgumentError ? e.msg : sprint(showerror, e)
    end
    @test neg_msg == "`offset()` has 1 non-finite value(s). First at row 4."
    bad_det = merge(data0, (value = [s == "presence" && i == 2 ? 2.0 : 0.0
                                    for (i, s) in enumerate(data0.isdm_source)],))
    @test_throws ArgumentError isdm_table(_SHARED, bad_det; family = fam, trait = :trait, unit = :site)
    bad_cnt = merge(data0, (value = [s == "abundance" && i == 1 ? -1.0 : 0.0
                                    for (i, s) in enumerate(data0.isdm_source)],))
    @test_throws ArgumentError isdm_table(_SHARED, bad_cnt; family = fam, trait = :trait, unit = :site)
    n = length(data0.value)
    @test_throws ArgumentError isdm_table(_SHARED, data0; family = fam, trait = :trait, unit = :site,
                                         n_trials = fill(2, n))
    @test_throws ArgumentError isdm_table(_SHARED, data0; family = fam, trait = :trait, unit = :site,
                                         weights = ones(n))
    @test_throws ArgumentError isdm_table(_SHARED, data0; family = fam, trait = :trait, unit = :site,
                                         n_trials = ones(Int, n + 1))
end

@testset "no method ambiguity on the iSDM door" begin
    ambs = Test.detect_ambiguities(GLLVModels)
    hits = filter(ambs) do (a, b)
        occursin("isdm", string(a)) || occursin("Isdm", string(a)) ||
            occursin("isdm", string(b)) || occursin("Isdm", string(b))
    end
    @test isempty(hits)
end

end
