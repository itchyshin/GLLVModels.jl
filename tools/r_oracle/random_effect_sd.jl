using DelimitedFiles, GLLVModels, LinearAlgebra, Test

const GL = GLLVModels
length(ARGS) == 2 || error("Usage: random_effect_sd.jl INPUT.csv ORACLE_DIR")
input, oracle = ARGS

function read_wide(path, delimiter)
    values, header = readdlm(path, delimiter, Float64; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(
        Tuple(name == "id" ? Int.(values[:, j]) : values[:, j] for (j, name) in enumerate(header))
    )
end

function oracle_data(tag)
    summary, _ = readdlm(joinpath(oracle, "$tag-fit.tsv"), '\t', Float64; header = true)
    sd, _ = readdlm(joinpath(oracle, "$tag-sd.tsv"), '\t', Any; header = true)
    parameters, _ = readdlm(joinpath(oracle, "$tag-par.tsv"), '\t', Any; header = true)
    return summary, sd, parameters
end

function at_r_coordinates(fit, parameters, eps, loglik)
    gaussian = fit.fit
    p, rank = size(gaussian.Λ)
    keys = parameters[:, 1]
    values = Float64.(parameters[:, 2])
    β = values[keys .== "b_fix"]
    ψ² = exp.(2 .* values[keys .== "theta_diag_B"])
    Λ = GL.unpack_lambda(values[keys .== "theta_rr_B"], p, rank)
    engine_fit = GL.GaussianPerVarFit(β, Λ, ψ² .+ eps^2, loglik, true, 0, ψ², eps)
    return GL.WideGaussianFit(engine_fit, fit.responses, nothing, fit.traits, fit.units)
end

function check_case(tag, form, data)
    fit = gllvm(form, data; unit = :id)
    summary, rows, parameters = oracle_data(tag)
    p, n = size(fit.responses)
    @test fit.fit.converged
    @test loglikelihood(fit) ≈ summary[1, 1] atol=3e-6 rtol=0
    @test fit.fit.fixed_residual_sd ≈ summary[1, 2] atol=2e-14 rtol=0
    @test repeat(fit.traits, n) == rows[:, 1]
    @test repeat(fit.units; inner=p) == rows[:, 2]
    target = reshape(Float64.(rows[:, 3]), p, n)
    fitted_sd = getREsd(fit)
    replay = at_r_coordinates(fit, parameters, summary[1, 2], summary[1, 1])
    reconstructed_sd = getREsd(replay; block = "diag_unit")
    @test size(fitted_sd) == (p, n)
    @test getREsd(fit; block = :diag_unit) == fitted_sd
    @test getREsd(fit; block = nothing) == fitted_sd
    @test GL.gaussian_pervar_marginal_loglik(
        replay.responses .- replay.fit.β, replay.fit.Λ, replay.fit.φ²
    ) ≈ summary[1, 1] atol=2e-11 rtol=0
    @info "Paired random-effect SD gaps" tag same_parameters = maximum(abs, reconstructed_sd .- target) independent = maximum(abs, fitted_sd .- target)
    for i in eachindex(target)
        @test reconstructed_sd[i] ≈ target[i] atol=1e-10 rtol=0
        @test fitted_sd[i] ≈ target[i] atol=1e-6 rtol=0
    end
    return fit
end

@testset "Pinned Gaussian diag_unit standard deviations" begin
    wide = read_wide(input, ',')
    fit = check_case("rank1", :(responses(a,b,c,d) ~ 1 + latent(1 | id, d=1, unique=true)), wide)
    wide2 = read_wide(joinpath(oracle, "rank2-data.tsv"), '\t')
    check_case("rank2", :(responses(a,b,c,d,e,f) ~ 1 + latent(1 | id, d=2, unique=true)), wide2)
    @test_throws ArgumentError getREsd(fit; block = "diag_unit_obs")
    @test_throws ArgumentError getREsd(fit; block = "diag_u")
    @test_throws ArgumentError getREsd(fit; block = "phy")
    @test_throws ArgumentError getREsd(fit; block = 1)
    old = gllvm(:(responses(a,b,c,d) ~ 1 + latent(1 | id, d=1, unique=false)), wide; unit=:id)
    @test_throws ArgumentError getREsd(old)
    @test (@test_deprecated r"Use latent_score_sd\(fit, y\)" getREsd(old.fit, old.responses; rotate = false)) ==
          latent_score_sd(old.fit, old.responses; rotate = false)
    flat_engine = GL.GaussianPerVarFit(fit.fit.β, zeros(size(fit.fit.Λ)), fit.fit.φ²,
        fit.fit.loglik, true, 0, fit.fit.ψ², fit.fit.fixed_residual_sd)
    flat = GL.WideGaussianFit(flat_engine, fit.responses, nothing, fit.traits, fit.units)
    unidentified = @test_logs (:warn, r"Hessian is not positive-definite") getREsd(flat)
    @test size(unidentified) == size(fit.responses)
    @test all(isnan, unidentified)
end

function long_table(data; predictor = false)
    labels = [name for name in keys(data) if !(name in (:id, :x))]
    count = length(data.id)
    permutation = reverse(1:count*length(labels))
    long = (response = repeat(string.(labels); inner=count)[permutation],
            unit = repeat(data.id, length(labels))[permutation],
            value = vcat((data[name] for name in labels)...)[permutation])
    return predictor ? merge(long, (; x = repeat(data.x, length(labels))[permutation])) : long
end

function check_long_case(tag, formula, data; rank, predictor = false)
    summary, rows, _ = oracle_data(tag)
    long = long_table(data; predictor)
    sd = summary[1, 2]
    options = (; K=rank, response=:response, unit=:unit, pervar=true, fixed_residual_sd=sd)
    native = gllvm(formula, long; options...)
    fit = gllvm(formula, long; keep_data=true, options...)
    @test native isa GL.GaussianPerVarFit
    @test fit.fit.β == native.β
    @test fit.fit.ψ² == native.ψ²
    @test fit.fit.Λ == native.Λ
    @test fit.formula == formula
    @test GL.terms(fit) == formula
    @test coef(fit) == native.β
    @test nobs(fit) == length(long.value)
    @test loglikelihood(fit) ≈ summary[1, 1] atol=3e-6 rtol=0
    p, n = size(fit.responses)
    @test repeat(fit.response_levels, n) == rows[:, 1]
    @test repeat(fit.units; inner=p) == rows[:, 2]
    @test size(fit.design) == (p, n, p + predictor)
    target = reshape(Float64.(rows[:, 3]), p, n)
    actual = getREsd(fit)
    @test size(actual) == (p, n)
    @test getREsd(fit; block=:diag_unit) == actual
    @test_throws ArgumentError getREsd(fit; block="diag_unit_obs")
    @info "Long Gaussian random-effect SD gap" tag max_gap=maximum(abs, actual .- target)
    for i in eachindex(target)
        @test actual[i] ≈ target[i] atol=1e-6 rtol=0
    end
    return actual
end

@testset "Retained long Gaussian unit-effect standard deviations" begin
    wide = read_wide(input, ',')
    long = long_table(wide)
    wide2 = read_wide(joinpath(oracle, "rank2-data.tsv"), '\t')
    rank1 = check_long_case("long-rank1", @formula(value ~ 1), wide; rank=1)
    rank2 = check_long_case("long-rank2", @formula(value ~ 1), wide2; rank=2)
    wide1 = gllvm(:(responses(a,b,c,d) ~ 1 + latent(1 | id, d=1, unique=true)), wide; unit=:id)
    wide2fit = gllvm(:(responses(a,b,c,d,e,f) ~ 1 + latent(1 | id, d=2, unique=true)), wide2; unit=:id)
    @test rank1 ≈ getREsd(wide1) atol=2e-8 rtol=0
    @test rank2 ≈ getREsd(wide2fit) atol=2e-8 rtol=0
    x = sin.(2 * pi * (1:length(wide.id)) ./ length(wide.id))
    c = (; id=wide.id, a=wide.a + .7*x, b=wide.b + .7*x,
                       c=wide.c + .7*x, d=wide.d + .7*x, x)
    check_long_case("long-covariate", @formula(value ~ 1 + x), c; rank=1, predictor=true)
    common = (; K=1, response=:response, unit=:unit, pervar=true, keep_data=true)
    @test_throws ArgumentError gllvm(@formula(value ~ 1), long; common...)
    @test_throws ArgumentError gllvm(@formula(value ~ 1), long; common..., fixed_residual_sd=true)
    @test_throws ArgumentError gllvm(@formula(value ~ 1), long; common..., fixed_residual_sd=0.01,
                                    missing=miss_control(response="include"))
    bad = merge(long, (; value=Union{Missing,Float64}[missing; long.value[2:end]]))
    @test_throws ArgumentError gllvm(@formula(value ~ 1), bad; common..., fixed_residual_sd=0.01)
end
