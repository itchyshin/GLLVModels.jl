using DelimitedFiles
using Distributions: Poisson
using GLLVModels
using StatsModels: nobs
using Test

const runtime = abspath("../gllvm-runtime")
@assert realpath(pathof(GLLVModels)) == realpath("src/GLLVModels.jl")

function csv(parts...)
    values, header = readdlm(joinpath(runtime, parts...), ',', Any; header = true)
    return values, Symbol.(vec(header))
end

@testset "Gaussian select_lv wide aliases" begin
    values, header = csv("gaussian-rank-separating", "fixture.csv")
    @test header == [:id, :a, :b, :c, :d]
    wide = (id = Int.(values[:, 1]), a = Float64.(values[:, 2]),
            b = Float64.(values[:, 3]), c = Float64.(values[:, 4]), d = Float64.(values[:, 5]))
    canonical = :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false))
    legacy = :(traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false))
    options = (; unit = :id, d_max = 2, criterion = :bic_sites)
    got = select_lv(canonical, wide; options...)
    old = select_lv(legacy, wide; options...)
    @test got.K == old.K == [1, 2]
    @test got.best_k == old.best_k == 2
    @test got.converged == old.converged == [true, true]
    @test got.nparams == old.nparams
    for field in (:loglik, :aic, :bic, :bic_sites, :aicc)
        @test getproperty(got, field) ≈ getproperty(old, field) atol = 1e-8 rtol = 0
    end
    @test nobs(got.best) == nobs(old.best) == 4 * length(wide.id)
    @test predict(got.best) ≈ predict(old.best) atol = 1e-8 rtol = 0
end

@testset "Retained Poisson fresh prediction aliases" begin
    panel, header = csv("poisson-training-frame-1229", "pin", "long.csv")
    @test header == [:unit, :response, :count]
    data = (unit = Int.(panel[:, 1]), response = string.(panel[:, 2]),
            count = [x == "NA" ? missing : Int(x) for x in panel[:, 3]])
    old_data = (site = data.unit, species = data.response, count = data.count)
    options = (; K = 1, family = Poisson(), keep_data = true,
               missing = miss_control(response = "include"))
    canonical = gllvm(@formula(count ~ 1), data; response = :response, unit = :unit, options...)
    same_keys = gllvm(@formula(count ~ 1), data; species = :response, site = :unit, options...)
    legacy = gllvm(@formula(count ~ 1), old_data; species = :species, site = :site, options...)
    @test nobs(canonical) == nobs(same_keys) == nobs(legacy) == count(!ismissing, data.count)
    @test canonical.fit.converged && same_keys.fit.converged && legacy.fit.converged
    @test loglikelihood(canonical) ≈ loglikelihood(legacy) atol = 1e-8 rtol = 0
    @test loglikelihood(canonical) == loglikelihood(same_keys)

    values, header = csv("retained-fresh-1229", "candidate", "poisson-long-include-input.csv")
    @test header == [:row_key, :est, :unit, :aux, :response, :count]
    rows = (row_key = string.(values[:, 1]), est = Float64.(values[:, 2]),
            unit = [x == "NA" ? missing : Int(x) for x in values[:, 3]],
            aux = string.(values[:, 4]), response = string.(values[:, 5]))
    trait_rows = (; rows.row_key, rows.est, rows.unit, rows.aux, trait = rows.response)
    old_rows = (; rows.row_key, rows.est, site = rows.unit, rows.aux, species = rows.response)
    for type in (:link, :response), re_form in (nothing, :zero)
        got = predict(canonical, rows; type, re_form, format = :r_table)
        alias = predict(canonical; newdata = trait_rows, type, re_form, format = :r_table)
        same = predict(same_keys, rows; type, re_form, format = :r_table)
        old = predict(legacy, old_rows; type, re_form, format = :r_table)
        @test keys(got) == (:row_key, :unit, :aux, :response, :est)
        @test keys(alias) == (:row_key, :unit, :aux, :trait, :est)
        @test keys(old) == (:row_key, :site, :aux, :species, :est)
        @test got.row_key == old.row_key == alias.row_key == rows.row_key
        @test isequal(got.unit, old.site) && isequal(got.unit, rows.unit)
        @test got.response == old.species == alias.trait == rows.response
        @test got.est == alias.est == same.est
        @test got.est ≈ old.est atol = 1e-8 rtol = 0
        @test got.est[1] == got.est[end]
    end
end

function replay_summary(fit)
    meta = fit.prior_metadata
    return [coef(fit)..., fit.pars.σ_eps, loglikelihood(fit),
            meta.fixed_effect_penalty, meta.residual_sd_penalty, -meta.objective]
end

@testset "Gaussian prior replay selector aliases" begin
    panel, header = csv("prior-replay", "pin", "panel.csv")
    @test header == [:response, :unit, :value, :other]
    data = (response = string.(panel[:, 1]), unit = Int.(panel[:, 2]),
            value = Float64.(panel[:, 3]), other = Float64.(panel[:, 4]))
    legacy(d) = (species = d.response, site = d.unit, value = d.value, other = d.other)
    prior = (prior = ["normal(0,0.6)", "gamma(0.8,2)"],
             class = ["fixef", "residual_sd"], dpar = ["mu", "sigma"],
             coef = ["a::(Intercept)", "(Intercept)"], scale = ["link", "natural_sd"])
    options = (; K = 0, keep_data = true, control = gllvmTMBcontrol(priors = prior))
    canonical = gllvm(@formula(value ~ 1), data; response = :response, unit = :unit, options...)
    old = gllvm(@formula(value ~ 1), legacy(data); species = :species, site = :site, options...)
    reversed = map(reverse, data)
    changed = merge(reversed, (; value = reversed.value .+ 0.13 .* sin.(reversed.unit .* 0.76)))
    for (a, b) in (
        (canonical, old),
        (update(canonical), update(old)),
        (update(canonical; data = changed), update(old; data = legacy(changed))),
        (update(canonical; data = changed, formula = @formula(other ~ 1)),
         update(old; data = legacy(changed), formula = @formula(other ~ 1))),
    )
        @test a.converged && b.converged
        column = terms(a).lhs.sym
        @test column == terms(b).lhs.sym
        measured_a = getproperty(modelframe(a), column)
        measured_b = getproperty(modelframe(b), column)
        @test count(!ismissing, measured_a) == count(!ismissing, measured_b) == length(data.value)
        @test measured_a == measured_b
        @test replay_summary(a) ≈ replay_summary(b) atol = 1e-10 rtol = 0
        se_a, se_b = standard_errors(a), standard_errors(b)
        @test se_a.term == se_b.term
        @test se_a.pd_hessian && se_b.pd_hessian
        @test se_a.se ≈ se_b.se atol = 1e-10 rtol = 0
    end
end
