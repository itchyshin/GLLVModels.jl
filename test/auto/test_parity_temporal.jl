# Self-check of the temporal models, no R values (row ext_temporal, refs #1649).
#
# No number in this file comes from R, so a pass is not evidence of agreement
# with gllvmTMB. Longitudinal Gaussian temporal source: every covariance,
# log-likelihood, and forecast moment below is recomputed from the AR1/OU
# correlation and the trait block (diag, L L', or λλ' [+ diag]), then checked
# against Distributions.MvNormal. Nothing here calls the package covariance
# builder. Workflows that the 16 Dec scorecard left NOT_RUN:
# temporal_indep / temporal_dep / temporal_latent, extract_temporal,
# forecast_temporal, profile_temporal, compare_temporal, bootstrap_temporal,
# and update.

using Test, LinearAlgebra, Random, Statistics, Distributions, GLLVModels

const GM = GLLVModels
const TRAITS = ["t1", "t2", "t3"]
const _PHI_CAP = 1 - 1e-6

# gllvmTMB time map: phi = (1 - 1e-6) tanh(theta), kappa = exp(theta).
ar1_theta(phi) = atanh(phi / _PHI_CAP)
ou_theta(kappa) = log(kappa)

function temporal_corr(structure::Symbol, a::Real, t1::Real, t2::Real)
    if structure === :ar1
        k = Int(abs(round(t1 - t2)))
        return k == 0 ? 1.0 : float(a)^k
    end
    return exp(-float(a) * abs(t1 - t2))
end

function coef_trait(name)
    hits = [t for t in TRAITS if occursin(t, string(name))]
    length(hits) == 1 || error("coefficient name $(name) matched $hits")
    return only(hits)
end

"""Trait covariance at one state, built from the generating pieces."""
function sigma_from_parts(mode::Symbol, psi, lambda, L; with_unique::Bool=false)
    if mode === :indep
        return Matrix(Diagonal(collect(Float64, psi)))
    elseif mode === :dep
        return L * L'
    end
    S = collect(Float64, lambda) * collect(Float64, lambda)'
    with_unique && (S = S + Matrix(Diagonal(collect(Float64, psi))))
    return S
end

"""Optimizer vector in gllvmTMB `opt\$par` order for an unreplicated temporal source."""
function pack_theta(beta, sigma, structure, a, mode, psi, lambda, L; with_unique::Bool=false)
    th = structure === :ar1 ? ar1_theta(a) : ou_theta(a)
    head = vcat(collect(Float64, beta), log(float(sigma)), th)
    if mode === :indep
        return vcat(head, 0.5 .* log.(collect(Float64, psi)))
    elseif mode === :dep
        return vcat(head, GM.pack_lambda(L))
    elseif with_unique
        return vcat(head, GM.pack_lambda(reshape(collect(Float64, lambda), :, 1)),
            0.5 .* log.(collect(Float64, psi)))
    else
        return vcat(head, GM.pack_lambda(reshape(collect(Float64, lambda), :, 1)))
    end
end

function marker_term(mode::Symbol, structure::Symbol; with_unique::Bool=false)
    bar = :(0 + trait | series)
    if mode === :indep
        return temporal_indep(bar, :time; structure=structure)
    elseif mode === :dep
        return temporal_dep(bar, :time; structure=structure)
    else
        return temporal_latent(bar, :time; d=1, structure=structure, unique=with_unique)
    end
end

"""Dense marginal covariance in data-row order. Same-series blocks are K(t) .* Sigma."""
function dense_marginal(series, times, traits, Sigma, structure, a, sigma)
    n = length(series)
    idx = Dict(t => i for (i, t) in enumerate(TRAITS))
    V = zeros(n, n)
    s2 = float(sigma)^2
    for j in 1:n, i in j:n
        v = 0.0
        if series[i] == series[j]
            v = temporal_corr(structure, a, times[i], times[j]) *
                Sigma[idx[traits[i]], idx[traits[j]]]
        end
        i == j && (v += s2)
        V[i, j] = v
        V[j, i] = v
    end
    return V
end

"""Block-diagonal Kronecker twin: within a series, time-major and trait-fast, `kron(K, Sigma)`."""
function kron_marginal(series, times, traits, Sigma, structure, a, sigma)
    n = length(series)
    V = zeros(n, n)
    s2 = float(sigma)^2
    p = length(TRAITS)
    for s in unique(series)
        rows = findall(==(s), series)
        ut = unique(times[rows])
        @assert traits[rows] == repeat(TRAITS, length(ut))
        @assert times[rows] == reduce(vcat, (fill(t, p) for t in ut))
        K = [temporal_corr(structure, a, ut[i], ut[j]) for i in eachindex(ut), j in eachindex(ut)]
        block = kron(K, Sigma) + s2 * I
        for (a_i, i) in enumerate(rows), (b_j, j) in enumerate(rows)
            V[i, j] = block[a_i, b_j]
        end
    end
    return V
end

"""Exact Gaussian log-density, Cholesky form, independent of Distributions."""
function gaussian_loglik(mu, V, y)
    F = cholesky(Symmetric(V))
    r = F.L \ (y .- mu)
    n = length(y)
    return -0.5 * (n * log(2π) + logdet(F) + dot(r, r))
end

function mvn_loglik(mu, V, y)
    return logpdf(MvNormal(collect(Float64, mu), Matrix(V)), collect(Float64, y))
end

# Conditional moments of a joint Gaussian [y_o; y_f].
function conditional_moments(mu_o, mu_f, Voo, Vof, Vff, y)
    F = cholesky(Symmetric(Voo))
    mean = mu_f .+ Vof' * (F \ (y .- mu_o))
    W = F \ Vof
    Var = Matrix(Symmetric(Vff .- Vof' * W))
    return mean, Var
end

function contract_error(f, pattern; kind=nothing)
    err = try
        f()
        nothing
    catch e
        e
    end
    err isa TemporalContractError || return false
    occursin(pattern, err.message) || return false
    return kind === nothing || err.kind === kind
end

function simulate_case(; series_times, structure::Symbol, a::Real, mode::Symbol, seed::Integer,
        sigma::Real=0.35, psi=[0.9, 0.45, 1.15], lambda=[0.8, -0.35, 0.55],
        with_unique::Bool=false)
    series = String[]
    times = Float64[]
    traits = String[]
    for (s, ts) in series_times
        for t in ts, j in TRAITS
            push!(series, s)
            push!(times, float(t))
            push!(traits, j)
        end
    end
    L = mode === :dep ? [1.10 0.0 0.0; 0.30 0.70 0.0; -0.20 0.25 0.60] : nothing
    Sigma = sigma_from_parts(mode, psi, lambda, L; with_unique=with_unique)
    skel = (series=series, time=times, trait=traits, value=zeros(length(series)))
    _, X, names = GM._temporal_design(@formula(value ~ 0 + trait), skel)
    order = [coef_trait(n) for n in names]
    beta_map = Dict("t1" => 0.2, "t2" => -0.4, "t3" => 0.7)
    beta = [beta_map[t] for t in order]
    mu = [beta_map[t] for t in traits]
    X * beta ≈ mu || error("trait-intercept design does not match coefficient order $(names)")
    V = dense_marginal(series, times, traits, Sigma, structure, a, sigma)
    Vk = kron_marginal(series, times, traits, Sigma, structure, a, sigma)
    rng = MersenneTwister(seed)
    y = mu .+ cholesky(Symmetric(V)).L * randn(rng, length(mu))
    data = (series=series, time=times, trait=traits, value=y)
    theta = pack_theta(beta, sigma, structure, a, mode, psi, lambda, L; with_unique=with_unique)
    term = marker_term(mode, structure; with_unique=with_unique)
    return (; data, theta, V, Vk, mu, Sigma, beta, sigma=float(sigma), a=float(a),
        structure, mode, series, times, traits, term, psi=collect(Float64, psi),
        lambda=collect(Float64, lambda), L, with_unique, names)
end

function fit_case(case; start=case.theta, iterations::Integer=0, g_tol::Real=1e-6)
    return fit_temporal_gllvm(case.data; formula=@formula(value ~ 0 + trait),
        temporal=case.term, start=start, iterations=iterations, g_tol=g_tol)
end

function assert_exact_loglik(case, fit)
    @test case.Vk ≈ case.V atol=1e-12
    # Rank-1 latent blocks are singular; residual noise makes the marginal PD.
    @test eigmin(Symmetric(case.Sigma)) > -1e-8
    @test eigmin(Symmetric(case.V)) > 0
    @test fit.beta ≈ case.beta atol=1e-12
    @test fit.sigma_eps ≈ case.sigma atol=1e-12
    @test fit.time_value ≈ case.a atol=1e-12
    @test fit.Sigma_T ≈ case.Sigma atol=1e-10
    @test fit.spec.traits == TRAITS
    @test fit.spec.mode === case.mode
    @test fit.spec.structure === case.structure
    dense = gaussian_loglik(case.mu, case.V, case.data.value)
    mvn = mvn_loglik(case.mu, case.V, case.data.value)
    @test dense ≈ mvn atol=1e-10
    @test fit.loglik ≈ dense atol=1e-8
    @test loglikelihood(fit) ≈ mvn atol=1e-8
    layout = GM.TemporalLayout(size(fit.X, 2), fit.spec)
    @test length(case.theta) == layout.total
    @test fit.parameter_names[layout.time] == "theta_temporal_time"
    @test dof(fit) == length(fit.parameters)
    @test nobs(fit) == length(fit.y)
    @test aic(fit) ≈ -2 * fit.loglik + 2 * dof(fit) atol=1e-10
    @test bic(fit) ≈ -2 * fit.loglik + dof(fit) * log(nobs(fit)) atol=1e-10
end

function extracted_sigma(ex, mode; with_unique::Bool)
    if mode === :indep
        return Matrix(Diagonal(ex.variance.value))
    end
    S = ex.loadings * ex.loadings'
    if with_unique
        S = S + Matrix(Diagonal(ex.variance.value))
    end
    return S
end

function assert_extract(case, fit)
    ex = extract_temporal(fit)
    @test ex.parameters.mode == String(case.mode)
    @test ex.parameters.structure == String(case.structure)
    @test ex.parameters.workflow == "unreplicated"
    @test ex.parameters.n_series == length(unique(case.series))
    @test ex.parameters.n_pairs == length(unique(zip(case.series, case.times)))
    @test ex.time.parameter == (case.structure === :ar1 ? "phi" : "ou_rate")
    @test ex.time.value ≈ case.a atol=1e-12
    @test issorted(collect(zip(ex.pair_index.series, ex.pair_index.time)))
    @test ex.pair_index.series[1] == "a"
    for s in unique(ex.pair_index.series)
        ix = findall(==(s), ex.pair_index.series)
        ts = ex.pair_index.time[ix]
        K = [temporal_corr(case.structure, ex.time.value, ts[i], ts[j]) for i in eachindex(ts), j in eachindex(ts)]
        @test K ≈ K' atol=1e-12
        @test all(diag(K) .≈ 1)
        @test eigmin(Symmetric(K)) > -1e-8
    end
    if case.mode === :indep
        @test ex.loadings === nothing
        @test ex.variance.trait == TRAITS
        @test ex.variance.component == fill("temporal_indep_variance", 3)
        @test ex.variance.value ≈ case.psi atol=1e-12
    elseif case.mode === :dep
        @test size(ex.loadings) == (3, 3)
        @test isempty(ex.variance.value)
        @test ex.loadings ≈ case.L atol=1e-10
    else
        @test size(ex.loadings) == (3, 1)
        @test vec(ex.loadings) ≈ case.lambda atol=1e-10
        if case.with_unique
            @test ex.variance.trait == TRAITS
            @test ex.variance.component == fill("temporal_Psi_variance", 3)
            @test ex.variance.value ≈ case.psi atol=1e-12
        else
            @test isempty(ex.variance.value)
        end
    end
    S = extracted_sigma(ex, case.mode; with_unique=case.with_unique)
    @test S ≈ S' atol=1e-12
    @test eigmin(Symmetric(S)) > -1e-8
    @test S ≈ fit.Sigma_T atol=1e-10
    @test S ≈ case.Sigma atol=1e-10
    # Marginal block rebuilt only from the extractor (time value + trait block).
    Vex = dense_marginal(case.series, case.times, case.traits, S, case.structure, ex.time.value, fit.sigma_eps)
    @test Vex ≈ case.V atol=1e-8
    @test eigmin(Symmetric(Vex)) > 0
end

function forecast_reference(fit, nd)
    series = string.(nd.series)
    times = Float64.(nd.time)
    traits = string.(nd.trait)
    obs = fit.data
    o_series = string.(obs.series)
    o_times = Float64.(obs.time)
    o_traits = string.(obs.trait)
    names = fit.spec.traits
    idx = Dict(t => i for (i, t) in enumerate(names))
    Sigma = fit.Sigma_T
    a = fit.time_value
    structure = fit.spec.structure
    s2 = fit.sigma_eps^2
    function cov_block(s1, t1, j1, s2, t2, j2)
        n1, n2 = length(s1), length(s2)
        C = zeros(n1, n2)
        for j in 1:n2, i in 1:n1
            v = 0.0
            if s1[i] == s2[j]
                v = temporal_corr(structure, a, t1[i], t2[j]) * Sigma[idx[j1[i]], idx[j2[j]]]
            end
            C[i, j] = v
        end
        return C
    end
    Voo = cov_block(o_series, o_times, o_traits, o_series, o_times, o_traits) + s2 * I
    Vff = cov_block(series, times, traits, series, times, traits) + s2 * I
    Vof = cov_block(o_series, o_times, o_traits, series, times, traits)
    beta_of = Dict(coef_trait(n) => fit.beta[j] for (j, n) in enumerate(fit.coefficient_names))
    mu_o = [beta_of[t] for t in o_traits]
    mu_f = [beta_of[t] for t in traits]
    return conditional_moments(mu_o, mu_f, Voo, Vof, Vff, fit.y)
end

function assert_forecast(fit, nd)
    mean, Var = forecast_reference(fit, nd)
    se = sqrt.(diag(Var))
    fc = forecast_temporal(fit, nd; se_fit=true)
    bare = forecast_temporal(fit, nd)
    @test keys(fc) == (:series, :time, :trait, :est, :se_fit)
    @test keys(bare) == (:series, :time, :trait, :est)
    @test fc.series == nd.series
    @test fc.time == nd.time
    @test fc.trait == nd.trait
    @test fc.est ≈ mean atol=1e-8
    @test bare.est ≈ fc.est atol=1e-12
    @test fc.se_fit ≈ se atol=1e-8
    @test all(isfinite, fc.est) && all(isfinite, fc.se_fit)
    @test all(>(0), fc.se_fit)
    @test eigmin(Symmetric(Var)) > -1e-8
    z = quantile(Normal(), 0.975)
    lower = fc.est .- z .* fc.se_fit
    upper = fc.est .+ z .* fc.se_fit
    @test all(lower .<= fc.est .<= upper)
    @test all(lower .< upper)
    qlo = [quantile(Normal(mean[i], se[i]), 0.025) for i in eachindex(mean)]
    qhi = [quantile(Normal(mean[i], se[i]), 0.975) for i in eachindex(mean)]
    @test lower ≈ qlo atol=1e-8
    @test upper ≈ qhi atol=1e-8
    # Conditional variance never exceeds the marginal variance.
    idx = Dict(t => i for (i, t) in enumerate(fit.spec.traits))
    marginal = [fit.Sigma_T[idx[t], idx[t]] + fit.sigma_eps^2 for t in string.(nd.trait)]
    @test all(fc.se_fit .^ 2 .<= marginal .+ 1e-8)
    return fc
end

function assert_horizon_monotone(fc, nd, last_time)
    # Marginal conditional SD grows as the occasion moves away from the fitted series.
    for s in unique(nd.series), tr in TRAITS
        ix = findall(i -> nd.series[i] == s && nd.trait[i] == tr, eachindex(nd.series))
        horizons = nd.time[ix] .- last_time[s]
        order = sortperm(horizons)
        ses = fc.se_fit[ix[order]]
        @test all(diff(ses) .>= -1e-8)
        @test ses[end] > ses[1]
    end
end

const REGULAR = ["a" => [1.0, 2.0, 3.0, 4.0], "b" => [1.0, 2.0, 3.0, 4.0]]
const UNBALANCED = ["a" => [1.0, 2.0, 4.0, 7.0], "b" => [1.0, 3.0, 6.0]]
const OU_GRID = ["a" => [0.0, 0.5, 1.5, 3.0], "b" => [0.25, 1.0, 2.75]]

@testset "ext_temporal self-check, no R values" begin
    @testset "exact marginal loglik vs MvNormal / Kronecker" begin
        specs = [
            (name="indep AR1 regular", series_times=REGULAR, structure=:ar1, a=0.65,
                mode=:indep, seed=20261216, with_unique=false),
            (name="indep AR1 unbalanced gaps", series_times=UNBALANCED, structure=:ar1, a=0.45,
                mode=:indep, seed=20261217, with_unique=false),
            (name="indep AR1 negative phi", series_times=REGULAR, structure=:ar1, a=-0.55,
                mode=:indep, seed=20261218, with_unique=false),
            (name="indep OU irregular", series_times=OU_GRID, structure=:ou, a=0.8,
                mode=:indep, seed=20261219, with_unique=false),
            (name="dep AR1 regular", series_times=REGULAR, structure=:ar1, a=0.5,
                mode=:dep, seed=20261220, with_unique=false),
            (name="dep OU irregular", series_times=OU_GRID, structure=:ou, a=1.25,
                mode=:dep, seed=20261221, with_unique=false),
            (name="latent AR1", series_times=REGULAR, structure=:ar1, a=0.7,
                mode=:latent, seed=20261222, with_unique=false),
            (name="latent unique AR1 unbalanced", series_times=UNBALANCED, structure=:ar1, a=0.4,
                mode=:latent, seed=20261223, with_unique=true),
            (name="latent OU irregular", series_times=OU_GRID, structure=:ou, a=0.6,
                mode=:latent, seed=20261224, with_unique=false),
            (name="latent unique OU irregular", series_times=OU_GRID, structure=:ou, a=0.9,
                mode=:latent, seed=20261225, with_unique=true),
        ]
        for spec in specs
            @testset "$(spec.name)" begin
                case = simulate_case(; series_times=spec.series_times, structure=spec.structure,
                    a=spec.a, mode=spec.mode, seed=spec.seed, with_unique=spec.with_unique)
                fit = fit_case(case)
                assert_exact_loglik(case, fit)
                assert_extract(case, fit)
            end
        end

        @testset "negative phi changes sign at an odd lag" begin
            case = simulate_case(; series_times=REGULAR, structure=:ar1, a=-0.55,
                mode=:indep, seed=20261218)
            i = findfirst(k -> case.series[k] == "a" && case.times[k] == 1.0 && case.traits[k] == "t1", eachindex(case.series))
            j = findfirst(k -> case.series[k] == "a" && case.times[k] == 2.0 && case.traits[k] == "t1", eachindex(case.series))
            k = findfirst(k -> case.series[k] == "a" && case.times[k] == 3.0 && case.traits[k] == "t1", eachindex(case.series))
            @test case.V[i, j] ≈ -0.55 * case.psi[1] atol=1e-12
            @test case.V[i, k] ≈ (-0.55)^2 * case.psi[1] atol=1e-12
            @test case.V[i, j] < 0 < case.V[i, k]
        end

        @testset "dep at a diagonal factor matches indep" begin
            indep = simulate_case(; series_times=UNBALANCED, structure=:ar1, a=0.45,
                mode=:indep, seed=20261217)
            L = Matrix(Diagonal(sqrt.(indep.psi)))
            theta = pack_theta(indep.beta, indep.sigma, :ar1, indep.a, :dep, indep.psi,
                indep.lambda, L)
            dep = fit_temporal_gllvm(indep.data; formula=@formula(value ~ 0 + trait),
                temporal=temporal_dep(:(0 + trait | series), :time; structure=:ar1),
                start=theta, iterations=0)
            indep_fit = fit_case(indep)
            @test dep.Sigma_T ≈ indep.Sigma atol=1e-10
            @test dep.loglik ≈ indep_fit.loglik atol=1e-8
            @test dof(dep) == dof(indep_fit) + 3
        end
    end

    @testset "forecast_temporal conditional Gaussian" begin
        unbalanced = simulate_case(; series_times=UNBALANCED, structure=:ar1, a=0.62,
            mode=:indep, seed=20261230)
        fit = fit_case(unbalanced)
        last_time = Dict("a" => 7.0, "b" => 6.0)
        # Trait-reversed and series-interleaved on purpose: est follows newdata rows.
        fut_series = String[]
        fut_time = Float64[]
        fut_trait = String[]
        plan = [("b", 13.0), ("a", 8.0), ("b", 7.0), ("a", 14.0), ("a", 10.0), ("b", 9.0)]
        for (s, t) in plan, tr in ("t3", "t1", "t2")
            push!(fut_series, s)
            push!(fut_time, t)
            push!(fut_trait, tr)
        end
        nd = (series=fut_series, time=fut_time, trait=fut_trait)
        fc = assert_forecast(fit, nd)
        assert_horizon_monotone(fc, nd, last_time)

        far = (series=fill("a", 3), time=fill(14.0, 3), trait=["t1", "t2", "t3"])
        fc_far = forecast_temporal(fit, far; se_fit=true)
        ix = findall(i -> nd.series[i] == "a" && nd.time[i] == 14.0, eachindex(nd.series))
        order = sortperm(nd.trait[ix])
        @test fc.se_fit[ix[order]] ≈ fc_far.se_fit atol=1e-8
        @test fc.est[ix[order]] ≈ fc_far.est atol=1e-8

        ou = simulate_case(; series_times=OU_GRID, structure=:ou, a=0.75,
            mode=:indep, seed=20261231)
        fit_ou = fit_case(ou)
        ou_series = String[]
        ou_time = Float64[]
        ou_trait = String[]
        for (s, t) in (("a", 3.4), ("a", 4.5), ("a", 7.0), ("b", 3.25), ("b", 5.0), ("b", 8.0)), tr in TRAITS
            push!(ou_series, s)
            push!(ou_time, t)
            push!(ou_trait, tr)
        end
        nd_ou = (series=ou_series, time=ou_time, trait=ou_trait)
        fc_ou = assert_forecast(fit_ou, nd_ou)
        assert_horizon_monotone(fc_ou, nd_ou, Dict("a" => 3.0, "b" => 2.75))
    end

    @testset "profile, compare, bootstrap, update" begin
        case = simulate_case(; series_times=REGULAR, structure=:ar1, a=0.55,
            mode=:indep, seed=20261240, sigma=0.4)
        # Cold-start `indep` so `update(indep; data=indep.data)` replays the same
        # call (this 24-obs AR(1) dataset is bimodal on Julia 1.11+ MersenneTwister).
        indep = fit_case(case; start=nothing, iterations=250, g_tol=1e-6)
        # Embed the indep MLE as a diagonal dep factor so dep starts on the
        # nested model. A successful search cannot lose likelihood.
        Ldep = Matrix(Diagonal(sqrt.(diag(indep.Sigma_T))))
        theta_dep = pack_theta(indep.beta, indep.sigma_eps, :ar1, indep.time_value,
            :dep, diag(indep.Sigma_T), case.lambda, Ldep)
        dep = fit_temporal_gllvm(case.data; formula=@formula(value ~ 0 + trait),
            temporal=temporal_dep(:(0 + trait | series), :time; structure=:ar1),
            start=theta_dep, iterations=250, g_tol=1e-6)
        theta_ou = pack_theta(indep.beta, indep.sigma_eps, :ou, 0.4, :indep,
            diag(indep.Sigma_T), case.lambda, nothing)
        ou = fit_temporal_gllvm(case.data; formula=@formula(value ~ 0 + trait),
            temporal=temporal_indep(:(0 + trait | series), :time; structure=:ou),
            start=theta_ou, iterations=250, g_tol=1e-6)
        @test indep.converged && dep.converged && ou.converged

        for fit in (indep, dep, ou)
            V = dense_marginal(string.(fit.data.series), Float64.(fit.data.time),
                string.(fit.data.trait), fit.Sigma_T, fit.spec.structure, fit.time_value, fit.sigma_eps)
            mu = fit.X * fit.beta
            @test fit.loglik ≈ gaussian_loglik(mu, V, fit.y) atol=1e-7
            @test fit.loglik ≈ mvn_loglik(mu, V, fit.y) atol=1e-7
            @test eigmin(Symmetric(fit.Sigma_T)) > -1e-8
        end

        @testset "compare_temporal LRT / AIC / BIC" begin
            tab = compare_temporal(indep=indep, dep=dep, ou=ou)
            @test tab.model == ["indep", "dep", "ou"]
            @test tab.logLik ≈ [loglikelihood(indep), loglikelihood(dep), loglikelihood(ou)] atol=1e-12
            @test tab.df == [dof(indep), dof(dep), dof(ou)]
            @test tab.df == [8, 11, 8]
            @test tab.AIC ≈ [aic(indep), aic(dep), aic(ou)] atol=1e-10
            @test tab.AIC ≈ -2 .* tab.logLik .+ 2 .* tab.df atol=1e-10
            @test tab.convergence == [0, 0, 0]
            n = nobs(indep)
            @test n == nobs(dep) == length(case.data.value)
            i_in, i_dep = 1, 2
            lrt = 2 * (tab.logLik[i_dep] - tab.logLik[i_in])
            @test lrt >= -1e-6
            @test (tab.AIC[i_dep] - tab.AIC[i_in]) ≈ -lrt + 2 * (tab.df[i_dep] - tab.df[i_in]) atol=1e-8
            @test (bic(dep) - bic(indep)) ≈ -lrt + (tab.df[i_dep] - tab.df[i_in]) * log(n) atol=1e-8
            @test bic(ou) ≈ -2 * loglikelihood(ou) + dof(ou) * log(nobs(ou)) atol=1e-10
        end

        @testset "profile_temporal peaks at the MLE" begin
            idx = GM.TemporalLayout(size(indep.X, 2), indep.spec).time
            mle_par = indep.parameters[idx]
            tr = GM._temporal_tmbprofile(indep; ystep=1.0, ytol=0.6, h=0.2)
            vals = [(th, v) for (th, v) in zip(tr.theta, tr.value) if v isa Real && isfinite(v)]
            @test length(vals) >= 3
            mle_rows = [v for (th, v) in vals if isapprox(th, mle_par; atol=1e-8)]
            @test !isempty(mle_rows)
            @test minimum(mle_rows) ≈ -indep.loglik atol=1e-4
            @test minimum(v for (_, v) in vals) ≈ minimum(mle_rows) atol=1e-4
            out = profile_temporal(indep; level=0.95, ystep=0.75, ytol=2.5, h=0.2)
            @test keys(out) == (:estimate, :lower, :upper)
            @test out.estimate ≈ indep.time_value atol=1e-8
            @test out.lower isa Float64 && out.upper isa Float64
            @test out.lower < out.estimate < out.upper
            @test all(isfinite, (out.estimate, out.lower, out.upper))
        end

        @testset "bootstrap_temporal" begin
            b1 = bootstrap_temporal(indep; n_boot=2, seed=20261216)
            b2 = bootstrap_temporal(indep; n_boot=2, seed=20261216)
            @test b1.replicate == [1, 2]
            @test b1.seed == b2.seed
            @test b1.time_estimate == b2.time_estimate
            @test b1.objective == b2.objective
            @test b1.convergence == b2.convergence
            @test b1.error == b2.error
            @test length(b1.seed) == 2
            @test all(s -> s isa Int && s >= 1, b1.seed)
            for i in 1:2
                if b1.convergence[i] === missing
                    @test !isempty(b1.error[i])
                    @test ismissing(b1.time_estimate[i])
                else
                    @test b1.convergence[i] in (0, 1, 2, 3)
                    @test b1.time_estimate[i] isa Float64
                    @test isfinite(b1.time_estimate[i])
                    @test abs(b1.time_estimate[i]) < 1
                    @test b1.objective[i] isa Float64 && isfinite(b1.objective[i])
                end
            end
            @test any(==(0), b1.convergence)
        end

        @testset "update" begin
            refreshed = update(indep; data=indep.data)
            @test refreshed isa TemporalGaussianFit
            @test refreshed.spec.mode === :indep
            @test refreshed.spec.structure === :ar1
            @test refreshed.y == indep.y
            @test refreshed.converged
            @test refreshed.loglik ≈ indep.loglik atol=1e-5
            @test refreshed.time_value ≈ indep.time_value atol=1e-5
            @test refreshed.Sigma_T ≈ indep.Sigma_T atol=1e-5
            held = update(indep; iterations=0)
            @test held.iterations == 0
            @test length(held.parameters) == length(indep.parameters)
            shifted = merge(indep.data, (value=indep.data.value .+ 0.5,))
            moved = update(indep; data=shifted, iterations=80, g_tol=1e-4)
            @test moved.y ≈ shifted.value
            @test isfinite(moved.loglik)
            @test moved.spec.mode === :indep
            as_dep = update(indep; temporal=temporal_dep(:(0 + trait | series), :time; structure=:ar1),
                iterations=40, g_tol=1e-4)
            @test as_dep.spec.mode === :dep
            @test as_dep.loadings !== nothing
            @test isfinite(as_dep.loglik)
        end
    end

    @testset "invalid inputs" begin
        case = simulate_case(; series_times=REGULAR, structure=:ar1, a=0.5,
            mode=:indep, seed=20261250)
        fit = fit_case(case)
        dep = fit_case(simulate_case(; series_times=REGULAR, structure=:ar1, a=0.5,
            mode=:dep, seed=20261251))
        future = (series=fill("a", 3), time=fill(5.0, 3), trait=TRAITS)
        @test contract_error(() -> extract_temporal(fit_gaussian_gllvm(randn(3, 8); K=1)),
            "temporal covariance term")
        @test contract_error(() -> forecast_temporal(dep, future), "temporal_indep()")
        @test contract_error(() -> forecast_temporal(fit, future; se_fit=1), "TRUE or FALSE")
        @test contract_error(() -> forecast_temporal(fit, [1, 2, 3]), "data frame")
        @test contract_error(() -> forecast_temporal(fit, (series=fill("a", 3), trait=TRAITS)),
            "missing required")
        @test contract_error(() -> forecast_temporal(fit, (series=fill("a", 3), time=fill(4.0, 3), trait=TRAITS)),
            "strictly after"; kind=:gllvmTMB_temporal_forecast_not_future)
        @test contract_error(() -> forecast_temporal(fit, (series=fill("new", 3), time=fill(5.0, 3), trait=TRAITS)),
            "existing series"; kind=:gllvmTMB_temporal_forecast_new_series)
        @test contract_error(() -> forecast_temporal(fit, (series=fill("a", 2), time=fill(5.0, 2), trait=["t1", "t2"])),
            "complete trait panel"; kind=:gllvmTMB_temporal_forecast_panel)
        @test contract_error(() -> forecast_temporal(fit, (series=fill("a", 3), time=fill(5.5, 3), trait=TRAITS)),
            "integer occasions")
        @test contract_error(() -> forecast_temporal(fit,
                (series=vcat(fill("a", 3), "a"), time=vcat(fill(5.0, 3), 5.0),
                    trait=vcat(TRAITS, "t1"))),
            "duplicate")
        @test contract_error(() -> compare_temporal(fit, dep), "must be named")
        @test contract_error(() -> compare_temporal(only=fit), "at least two")
        @test contract_error(() -> compare_temporal(a=fit, b=fit_gaussian_gllvm(randn(3, 8); K=1)),
            "native temporal fit")
        other = fit_case(simulate_case(; series_times=REGULAR, structure=:ar1, a=0.4,
            mode=:indep, seed=20261252))
        @test contract_error(() -> compare_temporal(a=fit, b=other), "identical response rows")
        @test contract_error(() -> profile_temporal(dep), "temporal_indep()")
        @test_throws ArgumentError profile_temporal(fit; level=1.2)
        @test_throws ArgumentError profile_temporal(fit; level=0)
        @test contract_error(() -> bootstrap_temporal(dep; n_boot=1), "temporal_indep()")
        @test contract_error(() -> bootstrap_temporal(fit; n_boot=0), "positive integer")
        @test contract_error(() -> bootstrap_temporal(fit; n_boot=1.5), "positive integer")
        @test contract_error(() -> bootstrap_temporal(fit; n_boot=1, seed=-1), "non-negative")
        @test contract_error(() -> predict(fit, future), "not yet available")
        @test contract_error(() -> confint(fit), "not available")
        @test_throws ArgumentError update(fit; iterations=-1)
        @test_throws ArgumentError update(fit; temporal=:not_a_term)
        @test_throws ArgumentError update(fit; g_tol=0)
        @test getLV(fit) === nothing
        @test getLV(dep) === nothing
    end

    @testset "method ambiguities" begin
        ambs = Test.detect_ambiguities(GLLVModels; recursive=false)
        temporal_names = Set([:extract_temporal, :forecast_temporal, :profile_temporal,
            :bootstrap_temporal, :compare_temporal, :fit_temporal_gllvm,
            :temporal_indep, :temporal_dep, :temporal_latent])
        function mentions(m::Method)
            m.name in temporal_names && return true
            for p in m.sig.parameters
                p === TemporalGaussianFit && return true
                p === TemporalTerm && return true
                p === TemporalContractError && return true
            end
            return false
        end
        hits = filter(pair -> mentions(pair[1]) || mentions(pair[2]), ambs)
        @test isempty(hits)
    end
end
