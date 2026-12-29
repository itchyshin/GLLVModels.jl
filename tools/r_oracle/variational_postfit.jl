using GLLVModels, DelimitedFiles, LinearAlgebra, Test
using Distributions: Binomial

out = only(ARGS)
read_table(name, type = Any) =
    readdlm(joinpath(out, "va-ordinary-$name.csv"), ',', type; header = true)
source, names = read_table("data")
data = NamedTuple{Tuple(Symbol.(vec(names)))}((String.(source[:, 1]),
    [Int.(source[:, j]) for j in 2:size(source, 2)]...))
formula = :(responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = false))
fit = gllvm(formula, data; unit = :unit, family = Binomial(), integration = :va)
rheader, hnames = read_table("header")
header = Dict(Symbol(key) => value for (key, value) in zip(hnames, rheader))
rpar, pnames = read_table("estimates")
rscores, _ = read_table("scores")
rloadings, _ = read_table("loadings")
ord = extract_ordination(fit; format = :r_matrix)
posterior = getLV(fit; se = true, format = :r_matrix)
orientation = sign(dot(vec(ord.loadings), Float64.(rloadings[:, 2])))

@testset "Variational point estimates and score uncertainty" begin
    @test orientation in (-1, 1)
    @test occursin("ELBO", summary(fit))
    @test_throws ArgumentError summary(fit; format = :bad)
    summary_table = summary(fit; format = :table)
    @test all(key -> getproperty(summary_table.header, key) == header[key],
              (:integration, :eval_method, :family, :link, :q, :p, :n, :objective_type))
    @test summary_table.header.converged
    @test !summary_table.header.calibrated
    @test summary_table.header.elbo ≈ header[:elbo] atol=1e-8 rtol=0
    @test collect(keys(summary_table.estimates)) == Symbol.(vec(pnames))
    @test summary_table.estimates.parameter == rpar[:, 1]
    for name in ("beta", "theta_rr", "m", "log_L_diag")
        selected = rpar[:, 1] .== name
        direction = name in ("theta_rr", "m") ? orientation : 1
        @test direction * summary_table.estimates.estimate[selected] ≈
              Float64.(rpar[selected, 2]) atol=1e-4 rtol=0
    end
    @test ord.row_id == ord.scores.rownames == rscores[:, 1]
    @test ord.loadings.rownames == rloadings[:, 1]
    @test ord.scores.colnames == ord.loadings.colnames == ("LV1",)
    @test orientation * vec(ord.scores) ≈ Float64.(rscores[:, 2]) atol=1e-4 rtol=0
    @test orientation * vec(ord.loadings) ≈ Float64.(rloadings[:, 2]) atol=1e-4 rtol=0
    @test vec(posterior.se) ≈ Float64.(rscores[:, 3]) atol=1e-4 rtol=0
    @test posterior.scores == ord.scores
    @test posterior.se.rownames == ord.scores.rownames
    @test posterior.se.colnames == ord.scores.colnames
    @test occursin("variational posterior", posterior.uncertainty_basis)
    @test !posterior.calibrated
    native = extract_ordination(fit)
    @test native.row_id == native.scores.rownames == data.unit
    @test native.loadings.rownames == ["r1", "r2", "r3", "r4"]
    @test native.scores["sample-100", "LV1"] == ord.scores[1, 1]
    @test native.loadings["r3", "LV1"] == ord.loadings[3, 1]
    @test getLV(fit) == native.scores == extract_latent_scores(fit)
    @test getLoadings(fit; rotate = "none") == native.loadings == extract_loadings(fit)
    @test extract_ordination(fit; component = "innovation").scores == native.scores
    @test iszero(extract_ordination(fit; component = "mean").scores)
    @test_logs (:warn, r"deprecated") getLV(fit; level = "B")
    @test_logs (:warn, r"deprecated") getLV(fit; level = "W")
    for f in (getLV, getLoadings, extract_loadings, extract_latent_scores, extract_ordination)
        @test f(fit; level = "unit_obs") === nothing
        @test_throws ArgumentError f(fit; level = "bad")
        @test_throws ArgumentError f(fit; format = :bad)
    end
    @test_throws ArgumentError extract_ordination(fit; component = "bad")
    for rotate in ("varimax", "promax")
        @test_throws ArgumentError getLV(fit; rotate)
        @test_throws ArgumentError getLoadings(fit; rotate)
    end
    native.scores.values[1] = NaN
    @test isfinite(getLV(fit)[1, 1])
    fit.variances .= 1
    @test_throws ArgumentError getLV(fit; se = true)
    @test getLV(fit) == ord.scores
end

@testset "Variational likelihood and unsupported operations" begin
    @test nobs(fit) == 400
    for f in (coef, fitted, residuals, predict, deviance, dof_residual, weights,
              loglikelihood, aic, bic)
        @test_throws ArgumentError f(fit)
    end
    @test_throws ArgumentError predict(fit, data)
    @test_throws ArgumentError predict(fit; newdata = data, type = :response)
    @test_throws ArgumentError fitted(fit; type = :link)
    @test_throws ArgumentError residuals(fit; type = :pearson)
end

println("Maximum differences for aligned scores, loadings and posterior SD: ", join((
    maximum(abs, orientation * vec(ord.scores) - Float64.(rscores[:, 2])),
    maximum(abs, orientation * vec(ord.loadings) - Float64.(rloadings[:, 2])),
    maximum(abs, vec(posterior.se) - Float64.(rscores[:, 3]))), ", "))
