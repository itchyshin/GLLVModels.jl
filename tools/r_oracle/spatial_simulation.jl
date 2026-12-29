using DelimitedFiles, GLLVModels, Random, Test
using GLLVModels: _SpatialGaussianFormulaFit, _SpatialGaussianUniqueFit, _coefficient_r_normals

@assert length(ARGS) in 3:5
assets, panels, oracle = ARGS
plot_dir = length(ARGS) >= 4 && ARGS[4] != "-" ? ARGS[4] : nothing
covariance_dir = length(ARGS) == 5 ? ARGS[5] : nothing
plot_dir === nothing || include("spatial_predictive.jl")
covariance_dir === nothing || include("spatial_covariance.jl")
read_table(directory, file, separator, T=Any) =
    first(readdlm(joinpath(directory, file), separator, T; header=true))
read_r(name, T=Any) = read_table(oracle, "$name.tsv", '\t', T)
nodes = read_table(assets, "spatial-nodes.csv", ',', Float64)
triangles = read_table(assets, "spatial-triangles.csv", ',', Int)
panel = read_table(panels, "informative-panel.tsv", '\t')
unit = String.(panel[:, 1])
coords = (unit=reverse(unit), x=reverse(Float64.(panel[:, 2])), y=reverse(Float64.(panel[:, 3])))
response = ["t$i" for i in 1:4]
values = Float64.(panel[:, 4:7])
wide = (; unit, NamedTuple{Tuple(Symbol.(response))}(Tuple(eachcol(values)))...)
long = (unit=repeat(unit; inner=4), response=repeat(response; outer=length(unit)),
        value=vec(permutedims(values)))
mesh = make_mesh(coords, [:x, :y]; mesh=(nodes, triangles), id_col=:unit)
grid_rows = read_r("grid")
grid = (unit=String.(grid_rows[:, 1]), response=String.(grid_rows[:, 2]),
        x=Float64.(grid_rows[:, 3]), y=Float64.(grid_rows[:, 4]))
seed = 584

# Keep the normal fitted-frame fields, but evaluate at the pinned R
# covariance point. Independent minimizers need not choose the same loadings.
function at_reference(object, parameters, mode)
    @test parameters[:, 1] == object.response_labels
    β, τ = (Float64.(parameters[:, j]) for j in (2, 3))
    κ, variance = Float64.(parameters[1, 4:5])
    Λ = Float64.(parameters[:, 6:end])
    model = object.fit
    exact = if mode == "unique"
        _SpatialGaussianUniqueFit(β, Λ, inv.(τ).^2, κ, variance, model.loglik,
                                  model.converged, model.nodes, model.tris)
    elseif model isa SPDEIndepFit
        SPDEIndepFit(β, τ, κ, variance, model.common, model.loglik, model.converged,
                     model.iterations, model.nodes, model.tris, model.α)
    else
        SPDELatentFit(β, Λ, κ, 1.0, variance, model.link, model.family, model.loglik,
                      model.converged, model.iterations, model.nodes, model.tris,
                      model.N, model.α)
    end
    return _SpatialGaussianFormulaFit(exact, object.y, object.locations, object.xy_cols,
        object.unit_key, object.response_key, object.unit_labels, object.response_labels,
        object.coefficient_prefix, object.row_order)
end

function check_residuals(reference, name; kwargs...)
    expected = read_r("unique-residual-$name")
    result = diagnostic_table(residuals(reference; kwargs...))
    @test result.var".row" == expected[:, 1]
    @test result.trait == expected[:, 2]
    @test result.observed ≈ Float64.(expected[:, 3]) atol=1e-13 rtol=0
    @test result.u ≈ Float64.(expected[:, 4]) atol=3e-10 rtol=0
    @test result.residual ≈ Float64.(expected[:, 5]) atol=3e-10 rtol=0
    @test result.status == expected[:, 6]
    return result
end

@testset "Quoted Gaussian spatial simulation and residuals" begin
    for (mode, term) in (
        ("indep", :(spatial(0 + response | coords, mesh=mesh, mode=:indep))),
        ("scalar", :(spatial(1 | unit, mesh=mesh))),
        ("dep", :(spatial(0 + response | coords, mesh=mesh, mode=:dep))),
        ("latent", :(spatial(0 + response | coords, mesh=mesh, mode=:latent))),
        ("unique", :(spatial(0 + response | coords, mesh=mesh, mode=:latent, unique=true))),
    )
        @testset "$mode" begin
            formula = :(value ~ 0 + response + $term)
            fitted_model = gllvm(formula, long; unit=:unit, kernel_env=(; mesh))
            parameters = read_r("$mode-parameters")
            reference = at_reference(fitted_model, parameters, mode)
            covariance_dir === nothing ||
                check_spatial_covariance(reference, fitted_model, covariance_dir, mode)
            rows = read_r("$mode-rows")
            prediction = predict(reference)
            @test prediction.unit == rows[:, 1]
            @test prediction.response == rows[:, 2]
            @test long.value ≈ Float64.(rows[:, 3]) atol=2e-13 rtol=0
            @test prediction.est ≈ Float64.(rows[:, 4]) atol=2e-8 rtol=0
            conditional = simulate(reference; nsim=2, seed, condition_on_RE=true)
            marginal = simulate(reference; nsim=2, seed)
            @test size(conditional) == size(marginal) == (length(long.value), 2)
            @test conditional ≈ read_r("$mode-conditional", Float64) atol=2e-8 rtol=0
            @test marginal ≈ read_r("$mode-marginal", Float64) atol=2e-8 rtol=0
            @test simulate(reference; seed)[:, 1] == marginal[:, 1]
            noise = _coefficient_r_normals(seed, length(long.value), Random.default_rng())
            sd = GLLVModels._spatial_observation_sd(fitted_model.fit)
            @test simulate(fitted_model; seed, condition_on_RE=true)[:, 1] ≈
                fitted(fitted_model) .+ sd .* noise atol=2e-13 rtol=0

            if mode == "unique"
                plot_dir === nothing || check_spatial_predictive(reference, plot_dir, seed)
                fresh = read_r("unique-fresh", Float64)
                @test simulate(reference; newdata=grid, nsim=2, seed) ≈ fresh atol=2e-8 rtol=0
                @test simulate(reference; newdata=grid, nsim=2, seed, condition_on_RE=true) ≈
                    fresh atol=2e-8 rtol=0
                @test fresh[1, :] != fresh[4, :] # same coordinate and response, independent errors
                @test check_residuals(reference, "exact"; scale=:uniform).method ==
                      fill("exact_family_cdf", length(long.value))
                full = check_residuals(reference, "full"; type=:simulation_rank,
                                       nsim=9, seed, scale=:uniform)
                selected = check_residuals(reference, "selected"; type=:simulation_rank,
                                           ndraws=9, seed, scale=:uniform, response="t3")
                @test maximum(abs, full.u[selected.var".row"] .- selected.u) > 1e-3
                @test all(full.condition_on_RE)
                @test all(!, check_residuals(reference, "unconditional";
                    type=:simulation_rank, nsim=9, seed, condition_on_RE=false).condition_on_RE)
                @test isempty(diagnostic_table(residuals(reference; response=String[])).u)
                @test_throws ArgumentError residuals(reference; response="unknown")
                @test_throws ArgumentError residuals(reference; response="t3", trait="t3")
                @test_throws ArgumentError residuals(reference; type=:simulation_rank, nsim=2, ndraws=3)
                @test_throws ArgumentError simulate(reference; nsim=0)
                @test_throws ArgumentError simulate(reference; n=2)
                @test_throws ArgumentError simulate(reference, 2; nsim=2)
                @test_throws ArgumentError simulate(reference; seed, rng=Xoshiro(seed))
                @test simulate(reference, 2; rng=Xoshiro(seed)) ==
                      simulate(reference; nsim=2, rng=Xoshiro(seed))

                wide_fit = gllvm(:(responses(t1,t2,t3,t4) ~ 1 +
                    spatial_latent(1 | coords, mesh=mesh, unique=true)), wide;
                    unit=:unit, kernel_env=(; mesh))
                @test simulate(at_reference(wide_fit, parameters, mode); seed) ≈
                    marginal[:, 1:1] atol=2e-8 rtol=0

                reordered = map(reverse, long)
                reverse_fit = gllvm(formula, reordered; unit=:unit, kernel_env=(; mesh))
                @test predict(reverse_fit).unit == reordered.unit
                @test predict(reverse_fit).response == reordered.response
                @test simulate(reverse_fit; seed, condition_on_RE=true)[:, 1] ≈
                    fitted(reverse_fit) .+ GLLVModels._spatial_observation_sd(reverse_fit.fit) .* noise
                rank = diagnostic_table(residuals(reverse_fit;
                    type=:simulation_rank, nsim=9, seed, response="t3"))
                @test rank.observed == reordered.value[rank.var".row"]
                @test rank.trait == reordered.response[rank.var".row"]
            end
        end
    end
end
