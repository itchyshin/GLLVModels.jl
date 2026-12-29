# julia --project=PROJECT spatial_scalar_public.jl ASSET_DIR R_OUTPUT_DIR
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

asset_directory, oracle_directory = ARGS
read_table(path, sep, T) = first(readdlm(path, sep, T; header=true))
asset(name, T) = read_table(joinpath(asset_directory, "spatial-$name.csv"), ',', T)
oracle(name, T) = read_table(joinpath(oracle_directory, "$name.tsv"), '\t', T)

nodes = asset("nodes", Float64)
triangles = asset("triangles", Int)
panel = oracle("panel", Any)
units = String.(panel[:, 1])
responses_in_data = ["t1", "t2", "t3"]
xy = Float64.(panel[:, 2:3])
Y = permutedims(Float64.(panel[:, 4:6]))
mesh = make_mesh((unit=reverse(units), x=reverse(xy[:, 1]), y=reverse(xy[:, 2])),
                 [:x, :y]; mesh=(nodes, triangles), id_col=:unit)
wide = (unit=units, t1=Y[1, :], t2=Y[2, :], t3=Y[3, :])
long = (unit=reverse(repeat(units; inner=3)),
        response=reverse(repeat(responses_in_data; outer=length(units))),
        value=reverse(vec(Y)))
A = spde_projector(nodes, triangles, xy)
Cdiag, G = spde_fem(nodes, triangles)

function implied_spatial_covariance(fit)
    precision = spde_precision(Cdiag, G, fit.κ, first(fit.τ))
    unit_covariance = Matrix(A * (cholesky(Symmetric(precision)) \ Matrix(A')))
    return kron(unit_covariance, Matrix{Float64}(I, length(fit.τ), length(fit.τ)))
end

function keyed_predictions(table)
    return Dict((u, r) => value for (u, r, value) in zip(table.unit, table.response, table.est))
end

@testset "Ordinary Gaussian tied spatial variance" begin
    wide_common = :(responses(t1, t2, t3) ~ 1 +
        spatial_indep(1 | coords, mesh = mesh, common = true))
    long_common = :(value ~ 0 + response +
        spatial_indep(0 + response | coords, mesh = mesh, common = true))
    wide_scalar = :(responses(t1, t2, t3) ~ 1 + spatial(1 | unit, mesh = mesh))
    long_scalar = :(value ~ 0 + response + spatial(1 | unit, mesh = mesh, mode = :scalar))
    for (layout, input, formula, equivalent) in (("wide", wide, wide_common, wide_scalar),
                                                ("long", long, long_common, long_scalar))
        @testset "$layout" begin
            fit = gllvm(formula, input; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
            scalar = gllvm(equivalent, input; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
            observed = fit.fit
            @test observed.converged && observed.common
            @test scalar.fit.converged && scalar.fit.common
            @test all(==(first(observed.τ)), observed.τ)
            @test 1 < observed.κ < 12
            @test scalar.fit.κ == observed.κ
            @test scalar.fit.τ == observed.τ
            @test loglikelihood(scalar) == loglikelihood(fit)
            @test predict(scalar) == predict(fit)
            @test predict(fit).unit == (layout == "wide" ? repeat(units; inner=3) : long.unit)
            @test predict(fit).response == (layout == "wide" ?
                repeat(responses_in_data; outer=length(units)) : long.response)

            ll, measured, df, kappa, sigma2, tau = vec(oracle("$layout-fit", Float64))
            covariance = implied_spatial_covariance(observed)
            covariance_error = maximum(abs, covariance .- oracle("$layout-covariance", Float64))
            @test covariance_error < 2e-4
            @test nobs(fit) == measured == length(Y)
            @test dof(fit) == df == length(responses_in_data) + 3
            @test loglikelihood(fit) ≈ ll atol=2e-6 rtol=0
            @test observed.κ ≈ kappa atol=2e-3 rtol=0
            @test observed.σ2 ≈ sigma2 atol=2e-5 rtol=0
            @test first(observed.τ) ≈ tau atol=2e-4 rtol=0

            full = keyed_predictions(predict(fit))
            fixed = keyed_predictions(predict(fit; re_form=:zero))
            r_rows = oracle("$layout-prediction", Any)
            @test length(full) == length(fixed) == size(r_rows, 1)
            for (unit, response, conditional_mean, fixed_mean) in eachrow(r_rows)
                @test full[(unit, response)] ≈ conditional_mean atol=2e-5 rtol=0
                @test fixed[(unit, response)] ≈ fixed_mean atol=2e-5 rtol=0
            end

            # Independent dense likelihood at the fitted covariance and fixed means.
            residual = vec(Y) .- [fixed[(u, r)] for u in units for r in responses_in_data]
            marginal = cholesky(Symmetric(covariance + observed.σ2 * I))
            dense_ll = -(length(residual) * log(2π) + logdet(marginal) +
                         dot(residual, marginal \ residual)) / 2
            @test dense_ll ≈ loglikelihood(fit) atol=1e-9 rtol=0
            println(layout, " | logLik=", loglikelihood(fit), " | range inverse=", observed.κ,
                    " | max covariance gap=", covariance_error,
                    " | dense logLik gap=", abs(dense_ll - loglikelihood(fit)))
        end
    end
    @test_throws "fixed rho = 1" gllvm(
        :(responses(t1, t2, t3) ~ 1 + spatial_indep(1 | coords, mesh = mesh, common = true, rho = 0)),
        wide; unit=:unit, kernel_env=(; mesh))
    @test_throws "κ_init must be positive" gllvm(wide_common, wide;
        unit=:unit, kernel_env=(; mesh), κ_init=0)
    @test_throws "optimizer controls" gllvm(wide_common, wide;
        unit=:unit, kernel_env=(; mesh), κ_fixed=4)
end
