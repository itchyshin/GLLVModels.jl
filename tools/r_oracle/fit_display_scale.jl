module FitDisplayScaleOracle

using DelimitedFiles, GLLVModels, Random, Test
using Distributions: Binomial

out = only(ARGS)
read_table(name, type = Any) = readdlm(joinpath(out, "$name.csv"), ',', type; header = true)
read_reference(name) = first(read_table("fit-display-$name-reference"))
function check_scale_error(fit)
    err = try
        sigma(fit)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("not defined", sprint(showerror, err))
end

@testset "Native Gaussian coefficient display" begin
    raw, _ = read_table("training")
    training = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]),
                x = Float64.(raw[:, 3]), z = Float64.(raw[:, 4]), y_slope = Float64.(raw[:, 6]))
    fit = gllvm(:(y_slope ~ 0 + response + slope(x + z | response)), training)
    p, n, fixed, ll, raw_code = vec(read_reference("native"))
    shown = sprint(show, MIME"text/plain"(), fit)
    @test occursin("responses=$(Int(p))", shown)
    @test occursin("unit = $(Int(n))", shown)
    @test occursin("Fixed effects: $(Int(fixed))", shown)
    @test occursin("ML log L = $(round(ll; digits = 3))", shown)
    @test occursin("converged = $(fit.converged)", shown)
    @test occursin("Gaussian slope fit", sprint(print, fit))
    @test !occursin("NamedTuple", shown)
    @test !occursin("convergence = $raw_code", shown)
    check_scale_error(fit)
end

@testset "Transported Gaussian bridge display" begin
    rng = MersenneTwister(48297)
    n = 56
    p = 4
    Y = [1.0, 0.7, -0.8, 0.5] * randn(rng, n)' + 0.45 * randn(rng, p, n)
    payload = bridge_fit(; y = Y, family = "gaussian", d = 1)
    open(joinpath(out, "fit-display-bridge-payload.csv"), "w") do io
        println(io, "family,d,n_traits,n_units,loglik,aic,bic,converged")
        println(io, join((payload.family, payload.d, payload.n_traits, payload.n_units,
                          payload.loglik, payload.aic, payload.bic, payload.converged), ','))
    end
    data = (; unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
    fit = gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)), data; unit = :unit)
    native_before = sprint(show, fit.fit)
    @test sprint(print, fit.fit) == native_before
    @test !occursin("Julia bridge", native_before)
    shown = sprint(io -> print(io, fit; rule = :gllvmtmb_julia))
    @test shown == sprint(io -> print(io, fit.fit; rule = "gllvmtmb_julia"))
    @test occursin("K = $(payload.d) | $(payload.n_traits) responses x $(payload.n_units)", shown)
    @test occursin("logLik = $(round(payload.loglik; digits = 4))", shown)
    @test occursin("AIC = $(round(payload.aic; digits = 2))", shown)
    @test occursin("BIC = $(round(payload.bic; digits = 2))", shown)
    @test occursin("converged = $(payload.converged)", shown)
    @test_throws ArgumentError sprint(io -> print(io, fit; rule = :unknown))
    check_scale_error(fit)
    check_scale_error(fit.fit)
end

@testset "Binomial VA display and likelihood refusal" begin
    values, _ = read_table("fit-display-va-response-reference", Int)
    p, n, rank, gh_nodes, elbo, r_status = vec(read_reference("va"))
    data = (; unit = 1:size(values, 1), a = values[:, 1], b = values[:, 2],
             c = values[:, 3], d = values[:, 4])
    formula = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
    fit = gllvm(formula, data; unit = :unit, family = Binomial(), integration = :va)
    @test fit.elbo ≈ elbo atol=1e-6 rtol=0
    @test nobs(fit) == p * n
    @test fit.gh_nodes == gh_nodes
    @test fit.fit.converged
    @test r_status == "healthy"
    shown = sprint(show, MIME"text/plain"(), fit)
    @test occursin("ELBO=$(round(elbo; digits = 4))", shown)
    @test occursin("Gauss–Hermite order = $(Int(gh_nodes))", shown)
    @test occursin("latent factors = $(Int(rank))", shown)
    @test !occursin("logLik", shown)
    @test !occursin("AIC", shown)
    @test !occursin("BIC", shown)
    for accessor in (loglikelihood, aic, bic)
        @test_throws ArgumentError accessor(fit)
    end
    check_scale_error(fit)
    small = map(column -> column[1:60], data)
    @test_throws ArgumentError gllvm(formula, small; unit = :unit, family = Binomial(), integration = :va)
    legacy = fit_binomial_gllvm_va(permutedims(values); K = 1)
    @test legacy isa GLLVModels.BinomialFit
    @test isfinite(legacy.loglik)
end

end
