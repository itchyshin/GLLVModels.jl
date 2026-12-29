using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using GLLVModels.StatsAPI: coefnames

asset_directory, oracle_directories... = ARGS
@assert !isempty(oracle_directories)

function read_asset(name, T)
    return first(readdlm(joinpath(asset_directory, "spatial-$name.csv"), ',', T; header=true))
end
read_table(directory, name, T=Any) =
    first(readdlm(joinpath(directory, "$name.tsv"), '\t', T; header=true))

nodes = read_asset("nodes", Float64)
triangles = read_asset("triangles", Int)
baseline = read_asset("panel", Any)
informative = read_table(first(oracle_directories), "informative-panel")

function fixture(panel)
    units = String.(panel[:, 1])
    x = Float64.(panel[:, 2])
    y = Float64.(panel[:, 3])
    outcomes = Float64.(panel[:, 4:end])
    names = Tuple(Symbol("t$i") for i in axes(outcomes, 2))
    wide = (; unit=units, NamedTuple{names}(Tuple(eachcol(outcomes)))...)
    order = reverse(eachindex(vec(transpose(outcomes))))
    long = (unit=repeat(units; inner=length(names))[order],
            response=repeat(string.(collect(names)); outer=length(units))[order],
            value=vec(permutedims(outcomes))[order])
    mesh_order = reverse(eachindex(units))
    coords = (unit=units[mesh_order], x=x[mesh_order], y=y[mesh_order])
    mesh = make_mesh(coords, [:x, :y]; mesh=(nodes, triangles), id_col=:unit)
    return (; wide, long, mesh, names)
end

keyed(prediction) = Dict(zip(zip(prediction.unit, prediction.response), prediction.est))
function ordered_covariance(fit, units)
    indices = Int.(indexin(units, fit.unit_labels))
    A = spde_projector(nodes, triangles, fit.locations[indices, :])
    Cdiag, G = spde_fem(nodes, triangles)
    model = fit.fit
    Q = spde_precision(Cdiag, G, model.κ, 1.0)
    U = Matrix(A * (cholesky(Symmetric(Q)) \ Matrix(A')))
    B = model.Λ * model.Λ' + Diagonal(model.ψ)
    return kron(U, B)
end

@testset "Unique Gaussian spatial field beside shared loadings" begin
    @test all(read_table(oracle, "informative-panel") == informative for oracle in oracle_directories)
    for (case, panel) in (("original", baseline), ("informative", informative))
        (; wide, long, mesh, names) = fixture(panel)
        outcomes = join(names, ", ")
        cases = (
            ("wide", Meta.parse("responses($outcomes) ~ 1 + spatial_latent(1 | coords, mesh = mesh, unique = true)"), wide),
            ("long", :(value ~ 0 + response + spatial(0 + response | coords, mesh = mesh,
                                                     mode = :latent, unique = true)), long),
        )
        for (layout, formula, data) in cases
            @testset "$case $layout" begin
                fit = gllvm(formula, data; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
                model = fit.fit
                @test model.converged
                @test size(model.Λ) == (length(names), 1)
                @test all(>(0), model.ψ)
                @test nobs(fit) == length(names) * length(wide.unit)
                @test dof(fit) == 3 * length(names) + 2
                cov = ordered_covariance(fit, wide.unit)
                fitted_rows = predict(fit)
                @test fitted_rows.unit == (layout == "long" ? data.unit : repeat(wide.unit; inner=length(names)))
                fitted_by_key = keyed(fitted_rows)
                fixed = Dict(zip(coefnames(fit), coef(fit)))
                grid = (unit=["s2", "interior"], response=["t1", "t3"],
                        x=[Float64(panel[2, 2]), 0.22], y=[Float64(panel[2, 3]), 0.32])
                for oracle in oracle_directories
                    file(kind, T=Any) = read_table(oracle, "$case-$layout-$kind", T)
                    reference_fit = file("fit", Float64)
                    @test loglikelihood(fit) ≈ reference_fit[1] atol=2e-6 rtol=0
                    @test nobs(fit) == reference_fit[2] && dof(fit) == reference_fit[3]
                    @test fit.fit.κ ≈ reference_fit[4] atol=2e-4 rtol=0
                    @test fit.fit.σ2 ≈ reference_fit[5] atol=2e-6 rtol=0
                    r_cov = kron(file("unit-cov", Float64), file("response-cov", Float64))
                    @test maximum(abs, cov .- r_cov) < 6e-5
                    @test all(abs(fitted_by_key[(row[1], row[2])] - row[3]) < 3e-5
                              for row in eachrow(file("training")))
                    @test all(abs(fixed[row[1]] - row[2]) < 2e-5 for row in eachrow(file("fixed")))
                end

                if case == "informative" && layout == "long"
                    @test minimum(model.ψ) > 0.1 && model.σ2 > 0.005
                    @test GLLVModels._spatial_unique_identified(model)
                    problem = GLLVModels._spatial_fitted_objective(fit; profile=true)
                    @test problem !== nothing
                    @test problem.objective(problem.θ) ≈ -loglikelihood(fit) atol=1e-8
                    fresh = predict(fit, grid)
                    conditional = predict(fit; se_fit=true)
                    fixed_fresh = predict(fit, grid; re_form=:zero)
                    covariance = vcov(fit)
                    wald = confint(fit; parm="b_fix[1]", level=.9, method=:wald)
                    profile = confint(fit; parm="b_fix[1]", level=.9)
                    @test all(isfinite, covariance)
                    @test conditional.est == fitted_rows.est
                    @test conditional.se_fit ≈ sqrt.(diag(covariance))[
                        Int.(indexin(fitted_rows.response, coefnames(fit)))] atol=1e-10
                    @test fresh.unit == grid.unit && fresh.response == grid.response
                    @test predict(fit; re_form=:zero).est == repeat(coef(fit); outer=length(wide.unit))[fit.row_order]

                    for oracle in oracle_directories
                        r_fresh = read_table(oracle, "fresh")
                        @test maximum(abs, fresh.est .- Float64.(r_fresh[:, 3])) < 3e-5
                        @test maximum(abs, fixed_fresh.est .- Float64.(r_fresh[:, 4])) < 2e-5
                        r_cov = read_table(oracle, "fixed-vcov", Float64)
                        r_wald = read_table(oracle, "fixed-wald", Float64)
                        r_profile = read_table(oracle, "fixed-profile", Float64)
                        @test maximum(abs, covariance .- r_cov) < 2e-5
                        @test maximum(abs, Matrix(wald) .- r_wald) < 5e-5
                        @test maximum(abs, Matrix(profile) .- r_profile) < 2e-4
                        moved = read_table(oracle, "objective")
                        for point in unique(moved[:, 1])
                            rows = moved[moved[:, 1] .== point, :]
                            @test rows[:, 2] == coefnames(fit)
                            beta, psi, lambda = (Float64.(rows[:, k]) for k in (3, 4, 5))
                            kappa, variance, nll = Float64.(rows[1, 6:8])
                            θ = vcat(beta, log(kappa), log(sqrt(variance)), log.(sqrt.(psi)), lambda)
                            @test problem.objective(θ) ≈ nll atol=2e-8 rtol=0
                        end
                    end

                    capped = gllvm(formula, data; unit=:unit, kernel_env=(; mesh), iterations=0)
                    @test !capped.fit.converged
                    @test all(isfinite, predict(capped).est)
                    unavailable = @test_logs (:warn, r"covariance is unavailable") vcov(capped)
                    @test all(isnan, unavailable)
                end
            end
        end
    end
end
