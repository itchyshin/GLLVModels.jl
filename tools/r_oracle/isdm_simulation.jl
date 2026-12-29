using GLLVModels, Distributions, DelimitedFiles, Random, Test, Logging, LinearAlgebra

root, fixture, out = ARGS
include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "isdm", "isdm_fixture_io.jl"))

function read_table(file, delimiter='\t')
    lines = readlines(file)
    labels = Symbol.(split(first(lines), delimiter))
    values = permutedims(reduce(hcat, split.(lines[2:end], delimiter)))
    return NamedTuple{Tuple(labels)}(Tuple(String.(col) for col in eachcol(values)))
end
read_report(name) = read_table(joinpath(root, name * ".tsv"))
function read_draws(name)
    values, _ = readdlm(joinpath(root, name * ".tsv"), '\t', Float64; header=true)
    return values
end

function sign_aligned_fit(fit, name)
    expected = read_draws(name)
    loading = expected[:, 1:1]
    covariance = loading * loading' + Diagonal(expected[:, 2].^2)
    unique_variance = fit.unique ? exp.(2 .* fit.theta_diag_B) : zeros(size(loading, 1))
    actual = fit.Λ * fit.Λ' + Diagonal(unique_variance)
    @test actual ≈ covariance atol=1e-4 rtol=0

    # Only rank one is represented here. Negate the loading and the fitted
    # scores together, leaving covariance, fitted eta and the objective intact.
    aligned = deepcopy(fit)
    if dot(fit.Λ, loading) < 0
        aligned.Λ .*= -1
        aligned.zhat .*= -1
    end
    @test aligned.Λ ≈ loading atol=1e-4 rtol=0
    return aligned
end

function matches_rank(report, name)
    expected = read_report(name)
    actual = diagnostic_table(report)
    @test actual.var".row" == parse.(Int, expected.var".row")
    @test actual.trait == expected.trait
    @test actual.trait_id == parse.(Int, expected.trait_id)
    @test actual.family == expected.family
    @test actual.family_id == parse.(Int, expected.family_id)
    @test actual.link_id == parse.(Int, expected.link_id)
    @test actual.observed == parse.(Float64, expected.observed)
    @test all(ismissing, actual.cdf_lower) && all(ismissing, actual.cdf_upper)
    @test actual.u ≈ parse.(Float64, expected.u) atol=1e-14 rtol=0
    @test actual.residual ≈ parse.(Float64, expected.residual) atol=1e-13 rtol=0
    @test actual.status == expected.status
    @test actual.scale == expected.scale
    @test actual.method == expected.method
    @test actual.nsim == parse.(Int, expected.nsim)
    @test actual.seed == parse.(Int, expected.seed)
    @test actual.condition_on_RE == (expected.condition_on_RE .== "TRUE")
    return actual
end

raw = read_table(fixture, ',')
data = (; raw.unit, raw.response, raw.isdm_source,
        value=parse.(Float64, raw.value), env=parse.(Float64, raw.env),
        obs=parse.(Float64, raw.obs), log_support=parse.(Float64, raw.log_support))
family = isdm_sources(
    literature=isdm_source(Poisson(); observation=:(~ 1 + obs)),
    survey=(Binomial(), CLogLogLink()),
    gbif=isdm_source(Poisson(); observation=:(~ 1 + obs)),
)
formula = :(value ~ 0 + response + response & env + offset(log_support) +
            latent(0 + response | unit, d=1, unique=false))
seed = 1924
@testset "Pinned integrated-source simulation and ranks" begin
    values = Vector{Union{Missing,Float64}}(data.value)
    values[[3,78,142]] .= missing
    fit = @test_logs (:warn, r"dropped 3 row") min_level=Logging.Warn gllvm(
        formula, merge(data, (; value=values)); family)
    @test fit.converged
    rows = read_report("training-rows")
    point = predict(fit)
    @test point.unit == rows.unit
    @test point.response == rows.response
    @test point.isdm_source == rows.isdm_source
    @test nobs(fit) == 177

    Random.seed!(731)
    expected_random = rand()
    Random.seed!(731)
    conditional = simulate(fit; nsim=3, seed, condition_on_RE=true)
    marginal = simulate(fit; nsim=3, seed)
    @test rand() == expected_random
    @test size(conditional) == size(marginal) == (177, 3)
    @test conditional == read_draws("conditional")
    aligned = sign_aligned_fit(fit, "loadings")
    @test simulate(aligned; nsim=3, seed) == read_draws("marginal")
    @test conditional != marginal
    @test simulate(fit; seed, condition_on_RE=true) == conditional[:, 1:1]

    fresh_report = read_report("fresh-rows")
    indices = parse.(Int, fresh_report.row)
    fresh = merge(map(x -> x[indices], data), (; unit=fresh_report.unit))
    @test predict(fit; newdata=fresh).isdm_source == fresh_report.isdm_source
    fresh_draws = simulate(fit; nsim=3, seed, newdata=fresh)
    @test fresh_draws == read_draws("fresh")
    @test fresh_draws == simulate(fit; nsim=3, seed, newdata=fresh, condition_on_RE=true)
    @test simulate(fit; rng=MersenneTwister(918)) == simulate(fit; rng=MersenneTwister(918))

    full = matches_rank(residuals(fit; type=:simulation_rank, nsim=3, scale=:uniform, seed),
                        "rank-conditional")
    selected = matches_rank(residuals(fit; type=:simulation_rank, ndraws=3, response="sp2",
                                    scale=:uniform, seed), "rank-selected")
    matches_rank(residuals(aligned; type=:simulation_rank, nsim=3, ndraws=3, seed,
                          condition_on_RE=false), "rank-marginal-normal")
    @test selected.var".row" == findall(==("sp2"), full.trait)
    @test maximum(abs, selected.u .- full.u[selected.var".row"]) > 0.01
    qq = predictive_check(fit; residual_type=:simulation_rank, nsim=3, seed)
    @test diagnostic_table(qq).nsim == fill(3, 177)
    @test length(qq.panels) == 4
    expected = read_report("rank-qq-points")
    for panel in qq.panels
        label, family_name = split(panel.label, " · ")
        match = (expected.trait .== label) .& (expected.family .== family_name)
        @test panel.theoretical ≈ parse.(Float64, expected.theoretical[match]) atol=1e-12 rtol=0
        @test panel.sample ≈ parse.(Float64, expected.sample[match]) atol=1e-13 rtol=0
    end
    svg = repr(MIME"image/svg+xml"(), qq)
    @test length(collect(eachmatch(r"<circle ", svg))) == nobs(fit)
    write(joinpath(out, "rank-qq-julia.svg"), svg)

    @test_throws ArgumentError simulate(fit; nsim=0)
    @test_throws ArgumentError simulate(fit; n=1)
    @test_throws ArgumentError simulate(fit; seed, rng=MersenneTwister(1))
    @test_throws ArgumentError simulate(fit; newdata=merge(fresh, (; isdm_source=fill("unknown", 4))))
    @test_throws ArgumentError residuals(fit; type=:simulation_rank, nsim=1)
    @test_throws ArgumentError residuals(fit; type=:simulation_rank, nsim=2, ndraws=3)
    @test_throws ArgumentError residuals(fit; type=:simulation_rank, seed=typemax(Int32))

    fixed = gllvm(:(value ~ 0 + response + response & env + offset(log_support)), data; family)
    @test fixed.converged && size(fixed.Λ, 2) == 0
    @test simulate(fixed; nsim=2, seed) == read_draws("zero-rank")
    @test simulate(fixed; nsim=2, seed) == simulate(fixed; nsim=2, seed, condition_on_RE=true)

    case = isdm_psi_case("psi4")
    unique_fit = gllvm(case.formula, read_isdm_csv(case.csv); family=case.family,
                       response=:trait, unit=:cell_id)
    @test unique_fit.converged && unique_fit.unique
    unique_conditional = simulate(unique_fit; nsim=2, seed, condition_on_RE=true)
    unique_marginal = simulate(unique_fit; nsim=2, seed)
    @test unique_conditional == read_draws("unique-conditional")
    aligned_unique = sign_aligned_fit(unique_fit, "unique-loadings")
    @test simulate(aligned_unique; nsim=2, seed) == read_draws("unique-marginal")
    @test unique_conditional != unique_marginal
end
