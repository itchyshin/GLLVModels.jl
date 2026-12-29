using DelimitedFiles, GLLVModels, LinearAlgebra, Test

asset_directory, oracle_directories... = ARGS
@assert !isempty(oracle_directories)
using GLLVModels.StatsAPI: coefnames

read_asset(name, T) = first(readdlm(joinpath(asset_directory, "spatial-$name.csv"),
                                   ',', T; header=true))
nodes = read_asset("nodes", Float64)
triangles = read_asset("triangles", Int)
panel = read_asset("panel", Any)
units = String.(panel[:, 1])
labels = ["t1", "t2", "t3"]
Y = permutedims(Float64.(panel[:, 4:6]))
mesh_order = reverse(eachindex(units))
locations = (unit=units[mesh_order], x=Float64.(panel[mesh_order,2]), y=Float64.(panel[mesh_order,3]))
mesh = make_mesh(locations, [:x, :y]; mesh=(nodes, triangles), id_col=:unit)
wide = (unit=units, t1=Y[1,:], t2=Y[2,:], t3=Y[3,:])
long_order = reverse(eachindex(vec(Y)))
long = (unit=repeat(units; inner=3)[long_order],
        response=repeat(labels; outer=length(units))[long_order], value=vec(Y)[long_order])

function implied_spatial_covariance(fit)
    provider = fit.fit
    site_order = [findfirst(==(unit), fit.unit_labels) for unit in units]
    projector = spde_projector(nodes, triangles, fit.locations[site_order, :])
    Cdiag, G = spde_fem(nodes, triangles)
    Q = spde_precision(Cdiag, G, provider.κ, 1.0)
    unit_covariance = Matrix(projector * (cholesky(Symmetric(Q)) \ Matrix(projector')))
    response_covariance = if provider isa SPDEIndepFit
        Diagonal(inv.(provider.τ .^ 2))
    else
        (provider.Λ * provider.Λ') / provider.τ^2
    end
    return kron(unit_covariance, response_covariance)
end

@testset "Standalone Gaussian spatial formulas" begin
    for mode in (:indep, :dep, :latent)
        kind = Symbol(:spatial_, mode)
        options = mode === :latent ? ", d = 1, unique = false" : ""
        wide_formula = Meta.parse("responses(t1,t2,t3) ~ 1 + $kind(1 | coords, mesh = mesh, rho = 1$options)")
        long_formula = Meta.parse("value ~ 0 + response + $kind(0 + response | coords, mesh = mesh, rho = 1$options)")
        for (layout, formula, data) in (("wide", wide_formula, wide), ("long", long_formula, long))
            @testset "$mode $layout" begin
                fit = gllvm(formula, data; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
                @test fit.fit.converged
                @test coefnames(fit) == labels
                @test nobs(fit) == 48
                predictions = predict(fit)
                by_key = Dict(zip(zip(predictions.unit, predictions.response), predictions.est))
                @test predictions.est == fitted(fit)

                profile_ci = confint(fit; parm="b_fix[1]", level=.9)
                @test profile_ci.rownames == ["b_fix[1]"]
                @test profile_ci.colnames == ("5.0 %", "95.0 %")
                @test all(isfinite, profile_ci)
                wald_ci = confint(fit; level=.9, method="wald")
                @test all(isfinite, wald_ci)
                @test !(Matrix(profile_ci) ≈ Matrix(wald_ci)[1:1, :])
                @test Matrix(confint(fit, [3, 1, 3]; level=.9, method=:wald)) ==
                    Matrix(wald_ci)[[3, 1, 3], :]
                indexed_wald = confint(fit; parm=["b_fix[3]", "b_fix[1]", "b_fix[3]"],
                                       level=.9, method=:wald)
                @test indexed_wald.rownames == ["b_fix[1]", "b_fix[3]"]
                @test Matrix(indexed_wald) == Matrix(wald_ci)[[1, 3], :]
                named_wald = confint(fit; parm=[labels[1], wald_ci.rownames[3]],
                                     level=.9, method=:wald)
                @test named_wald.rownames == wald_ci.rownames[[1, 3]]
                @test Matrix(named_wald) == Matrix(wald_ci)[[1, 3], :]
                if mode == :latent && layout == "long"
                    @test Matrix(confint(fit, "b_fix[1]"; level=.9, method="profile")) ==
                        Matrix(profile_ci)
                    around = coef(fit)[1] .+ (-1e-5, 1e-5)
                    unbracketed = @test_logs (:warn, r"incomplete bounds") confint(
                        fit; parm="b_fix[1]", level=.9, var"parm.range"=around)
                    @test all(isnan, unbracketed)
                    @test_throws ArgumentError confint(fit; method=:bootstrap)
                    @test_throws ArgumentError confint(fit; level=1)
                    @test_throws ArgumentError confint(fit; parm="b_fix[4]")
                    @test_throws ArgumentError confint(fit; parm=1.5)
                    @test_throws ArgumentError confint(fit; parm="log_kappa_spde")
                    @test_throws ArgumentError confint(
                        fit; parm=1, parm_range=around, var"parm.range"=around)
                end
                fixed_cov = vcov(fit)
                fixed_cor = vcov(fit; corr=true)
                conditional_se = predict(fit; se_fit=true)
                fixed_se = predict(fit; re_form=:zero, type=:response, var"se.fit"=true)
                @test keys(conditional_se) == (:unit, :response, :est, :se_fit)
                @test keys(fixed_se) == (:unit, :response, :est, Symbol("se.fit"))
                @test conditional_se.est == predictions.est
                @test conditional_se.se_fit == fixed_se[Symbol("se.fit")]
                @test conditional_se.se_fit ≈ sqrt.(diag(fixed_cov))[
                    Int.(indexin(conditional_se.response, labels))] atol=1e-10
                @test diag(fixed_cor) == ones(3)
                @test_throws ArgumentError predict(fit; se_fit=true, var"se.fit"=true)
                se_by_key = Dict(zip(zip(conditional_se.unit, conditional_se.response),
                                     conditional_se.se_fit))
                if layout == "long"
                    reference = GLLVModels._spatial_fitted_objective(fit)
                    profiled = GLLVModels._spatial_fitted_objective(fit; profile=true)
                    moved = copy(reference.θ)
                    moved[1] += 0.3
                    moved[4] -= 0.2
                    @test profiled.objective(moved) ≈ reference.objective(moved) atol=1e-9 rtol=0
                    cutoff = GLLVModels.quantile(GLLVModels.Chisq(1), .9) / 2
                    trace = GLLVModels._spatial_fixed_profile(profiled, 1, .5, cutoff + 1,
                                                             (-Inf, Inf))
                end
                covariance = implied_spatial_covariance(fit)
                if layout == "long"
                    mode_token = mode === :indep ? repr("indep") : repr(mode)
                    unified_formula = Meta.parse(
                        "value ~ 0 + response + spatial(0 + response | unit, mesh = mesh, " *
                        "mode = $mode_token, coords = [:x, :y]$options)")
                    unified = gllvm(unified_formula, data; unit=:unit, response=:response,
                                    kernel_env=(; mesh), g_tol=1e-7)
                    @test unified.fit.converged
                    @test dof(unified) == dof(fit) && nobs(unified) == nobs(fit)
                    @test loglikelihood(unified) ≈ loglikelihood(fit) atol=1e-8 rtol=0
                    @test implied_spatial_covariance(unified) ≈ covariance atol=1e-8 rtol=0
                    @test predict(unified) == predictions
                    if mode === :indep
                        legacy = @test_logs (:warn, r":diag uses compatibility") gllvm(
                            :(value ~ 0 + response + spatial(0 + response | coords,
                                                            mesh = mesh, mode = "diag")),
                            data; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
                        @test predict(legacy) == predictions
                    end
                end
                @test predictions.unit == (layout == "long" ? data.unit : repeat(data.unit; inner=3))
                grid = (unit=["s1", "interior", "outside", "interior", "s1"],
                        x=[0., .22, 3., .22, .22], y=[0., .32, 3., .32, .32],
                        est=fill(-999., 5), response=["t1", "t2", "t3", "t1", "t1"])
                fresh = @test_logs (:warn, r"1 newdata row.*outside the mesh") predict(fit, grid)
                fixed = predict(fit; newdata=grid, re_form=:zero, type="response")
                @test keys(fresh) == (:unit, :x, :y, :response, :est)
                @test fresh.unit == grid.unit && fresh.x == grid.x && fresh.response == grid.response
                @test fresh.est[3] == fixed.est[3] && fresh.est[4] == fresh.est[5]
                @test fresh.est[1] ≈ by_key[("s1", "t1")] atol=1e-12
                coords_only = Base.structdiff(grid, NamedTuple{(:unit,)})
                @test (@test_logs (:warn, r"outside the mesh") predict(fit, coords_only)).est == fresh.est
                without_xy = (; grid.unit, grid.response)
                @test (@test_logs (:warn, r"Cannot re-add the spatial field") predict(fit, without_xy)).est == fixed.est
                @test predict(fit, without_xy; var"re.form"=:(~0)).est == fixed.est
                unknown = merge(grid, (response=fill("unknown", 5),))
                @test_throws "unseen level" predict(fit, unknown)
                @test_throws ArgumentError predict(fit, grid; var"se.fit"=true)
                bad_locations = merge(locations, (unit=["unknown"; locations.unit[2:end]],))
                bad_mesh = make_mesh(bad_locations, [:x, :y]; mesh=(nodes, triangles), id_col=:unit)
                @test_throws "must label every fitted unit" gllvm(
                    formula, data; unit=:unit, kernel_env=(; mesh=bad_mesh))
                for oracle in oracle_directories
                    file(kind) = joinpath(oracle, "$mode-$layout-$kind.tsv")

                    r_profile, _ = readdlm(file("profile-ci"), '\t', Any; header=true)
                    r_wald, _ = readdlm(file("wald-ci"), '\t', Any; header=true)
                    @test vec(r_profile[:, 1]) == profile_ci.rownames
                    @test all(endswith.(String.(r_wald[:, 1]), labels))
                    if layout == "wide" || startswith(r_wald[1, 1], "response")
                        @test String.(r_wald[:, 1]) == wald_ci.rownames
                    end
                    @test maximum(abs, Matrix(profile_ci) .- Float64.(r_profile[:, 2:3])) < 2e-5
                    @test maximum(abs, Matrix(wald_ci) .- Float64.(r_wald[:, 2:3])) < 2e-5
                    if layout == "long"
                        r_trace, _ = readdlm(file("profile-trace"), '\t', Float64; header=true)
                        @test maximum(abs, trace.theta .- r_trace[:, 1]) < 2e-6
                        @test maximum(abs, Float64.(trace.value) .- r_trace[:, 2]) < 3e-5
                    end

                    r_vcov, vcov_header = readdlm(file("fixed-vcov"), '\t', Float64; header=true)
                    r_vcor, cor_header = readdlm(file("fixed-correlation"), '\t', Float64; header=true)
                    @test all(endswith.(String.(vec(vcov_header)), labels))
                    @test vcov_header == cor_header
                    @test maximum(abs, fixed_cov .- r_vcov) < 2e-6
                    @test maximum(abs, fixed_cor .- r_vcor) < 2e-5
                    se_rows, se_header = readdlm(file("training-se"), '\t', Any; header=true)
                    @test vec(se_header) == ["unit", "response", "se_fit"]
                    @test all(abs(se_by_key[(row[1], row[2])] - row[3]) < 5e-6
                              for row in eachrow(se_rows))
                    fit_rows = first(readdlm(file("fit"), '\t', Float64; header=true))
                    ll, measured, df, kappa, residual_var = vec(fit_rows)
                    predicted = first(readdlm(file("fresh"), '\t', Float64; header=true))
                    @test all(isapprox.(fresh.est, predicted[:,1]; atol=1e-5, rtol=1e-4))
                    @test all(isapprox.(fixed.est, predicted[:,2]; atol=1e-5, rtol=1e-4))
                    @test dof(fit) == df && nobs(fit) == measured
                    @test loglikelihood(fit) ≈ ll atol=2e-6 rtol=0
                    @test fit.fit.κ ≈ kappa atol=1e-3 rtol=1e-4
                    variance = mode === :indep ? fit.fit.σ2 : fit.fit.dispersion
                    @test variance ≈ residual_var atol=1e-5 rtol=1e-4
                    oracle_covariance = first(readdlm(file("covariance"), '\t', Float64; header=true))
                    @test all(isapprox.(covariance, oracle_covariance; atol=2e-4, rtol=1e-4))
                    oracle_predictions, header = readdlm(file("prediction"), '\t', Any; header=true)
                    @test vec(header) == ["unit", "response", "est"]
                    oracle_by_key = Dict((row[1], row[2]) => row[3] for row in eachrow(oracle_predictions))
                    @test keys(by_key) == keys(oracle_by_key)
                    @test all(isapprox(by_key[key], oracle_by_key[key]; atol=1e-5, rtol=1e-4)
                              for key in keys(oracle_by_key))
                end
            end
        end
    end
end

@testset "Ordinary Gaussian spatial predictions retain the identity scale" begin
    formula = :(responses(t1, t2, t3) ~ 1 + spatial_latent(1 | coords, mesh = mesh, rho = 1))
    shift = [80.0, -60.0, 45.0]
    shifted = merge(wide, (t1=wide.t1 .+ shift[1], t2=wide.t2 .+ shift[2],
                           t3=wide.t3 .+ shift[3]))
    baseline = gllvm(formula, wide; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
    fit = gllvm(formula, shifted; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
    @test fit.fit.converged
    @test loglikelihood(fit) ≈ loglikelihood(baseline) atol=2e-6 rtol=0
    @test all(isapprox.(implied_spatial_covariance(fit), implied_spatial_covariance(baseline);
                        atol=2e-4, rtol=1e-4))
    @test predict(fit).est ≈ predict(baseline).est .+ repeat(shift; outer=length(units)) atol=1e-4 rtol=0
end


@testset "Nonconverged Gaussian spatial inference returns NaN" begin
    formula = :(responses(t1, t2, t3) ~ 1 + spatial_latent(1 | coords, mesh = mesh))
    fit = gllvm(formula, wide; unit=:unit, kernel_env=(; mesh), iterations=0)
    @test !fit.fit.converged
    @test all(isnan, (@test_logs (:warn, r"Fixed-effect covariance is unavailable") vcov(fit)))
    point = predict(fit)
    uncertain = @test_logs (:warn, r"Fixed-effect covariance is unavailable") predict(fit; se_fit=true)
    @test uncertain.est == point.est
    @test all(isnan, uncertain.se_fit)
    for method in (:wald, :profile)
        intervals = @test_logs (:warn, r"incomplete bounds") confint(fit; method)
        @test all(isnan, intervals)
    end

    # A zero loading leaves the range coordinate unidentified, even if an
    # optimizer reports success at that point. Keep the fixed estimate and
    # refuse standard errors when the information block cannot be solved.
    native = fit.fit
    β = vec(sum(fit.y; dims=2)) / size(fit.y, 2)
    centered = fit.y .- β
    variance = sum(abs2, centered) / length(centered)
    ll = -length(centered) * (log(2π * variance) + 1) / 2
    flat = SPDELatentFit(β, zero(native.Λ), native.κ, 1.0, variance,
                         native.link, native.family, ll, true, 0,
                         native.nodes, native.tris, native.N, native.α)
    singular = typeof(fit)(flat, fit.y, fit.locations, fit.xy_cols, fit.unit_key,
                           fit.response_key, fit.unit_labels, fit.response_labels,
                           fit.coefficient_prefix, fit.row_order)
    @test all(isnan, (@test_logs (:warn, r"Fixed-effect covariance is unavailable") vcov(singular)))
end

@testset "Unified scalar spatial formulas" begin
    wide_formula = :(responses(t1, t2, t3) ~ 1 + spatial(1 | unit, mesh = mesh))
    long_formula = :(value ~ 0 + response + spatial(1 | unit, mesh = mesh, mode = :scalar))
    reference = gllvm(:(responses(t1, t2, t3) ~ 1 +
                          spatial_indep(1 | coords, mesh = mesh, common = true)),
                      wide; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
    for (layout, formula, data) in (("wide", wide_formula, wide), ("long", long_formula, long))
        fit = gllvm(formula, data; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
        @test fit.fit.converged && fit.fit.common
        @test all(==(first(fit.fit.τ)), fit.fit.τ)
        @test nobs(fit) == 48
        @test dof(fit) == dof(reference) == 6
        @test loglikelihood(fit) ≈ loglikelihood(reference) atol=1e-7 rtol=0
        @test implied_spatial_covariance(fit) ≈ implied_spatial_covariance(reference) atol=1e-7 rtol=0
        pred = predict(fit)
        @test pred.unit == (layout == "wide" ? repeat(data.unit; inner=3) : data.unit)
        by_key = Dict(zip(zip(pred.unit, pred.response), pred.est))
        for oracle in oracle_directories
            name = "unified-scalar-$layout"
            rfit = first(readdlm(joinpath(oracle, "$name-fit.tsv"), '\t', Float64; header=true))
            @test dof(fit) == rfit[3] && nobs(fit) == rfit[2]
            @test loglikelihood(fit) ≈ rfit[1] atol=2e-6 rtol=0
            reference_rows = first(readdlm(joinpath(oracle, "$name-prediction.tsv"),
                                           '\t', Any; header=true))
            @test length(by_key) == size(reference_rows, 1)
            @test all(abs(by_key[(row[1], row[2])] - row[3]) < 2e-5 for row in eachrow(reference_rows))
        end
    end

    for mode in (:indep, :dep, :latent)
        bad = Meta.parse("responses(t1,t2,t3) ~ 1 + spatial(1 | unit, mesh = mesh, mode = :$mode)")
        @test_throws "requires mode = :scalar" gllvm(bad, wide; unit=:unit, kernel_env=(; mesh))
    end
    @test_throws "requires mode = :indep" gllvm(
        :(value ~ 0 + response + spatial(0 + response | coords, mesh = mesh)),
        long; unit=:unit, kernel_env=(; mesh))
    @test_throws "requires mode = :indep" gllvm(
        :(value ~ 0 + response + spatial(0 + response | coords, mesh = mesh, mode = :scalar)),
        long; unit=:unit, kernel_env=(; mesh))
    @test_throws "requires a named `mesh`" gllvm(
        :(responses(t1, t2, t3) ~ 1 + spatial(1 | unit)),
        wide; unit=:unit, kernel_env=(; mesh))
    @test_throws "intercept or response intercepts" gllvm(
        :(value ~ 0 + response + spatial(1 + response | coords, mesh = mesh, mode = :dep)),
        long; unit=:unit, kernel_env=(; mesh))
end

@testset "Informative tied-variance Gaussian spatial fits" begin
    read_panel(oracle) = first(readdlm(joinpath(oracle, "informative-scalar-panel.tsv"),
                                       '\t', Any; header=true))
    panel = read_panel(first(oracle_directories))
    @test all(read_panel(oracle) == panel for oracle in oracle_directories)
    @test String.(panel[:, 1]) == units
    Y_strong = permutedims(Float64.(panel[:, 4:6]))
    wide_strong = merge(wide, (t1=Y_strong[1, :], t2=Y_strong[2, :], t3=Y_strong[3, :]))
    long_strong = merge(long, (value=vec(Y_strong)[long_order],))
    cases = (("wide", :(responses(t1, t2, t3) ~ 1 + spatial(1 | unit, mesh = mesh)), wide_strong),
             ("long", :(value ~ 0 + response + spatial(1 | unit, mesh = mesh, mode = :scalar)),
              long_strong))
    for (layout, formula, data) in cases
        fit = gllvm(formula, data; unit=:unit, kernel_env=(; mesh), g_tol=1e-7)
        @test fit.fit.converged && fit.fit.common
        @test 1 < fit.fit.κ < 12
        @test all(==(first(fit.fit.τ)), fit.fit.τ)
        covariance = implied_spatial_covariance(fit)
        @test minimum(diag(covariance)) > 0.01
        pred = predict(fit)
        by_key = Dict(zip(zip(pred.unit, pred.response), pred.est))
        fixed = Dict(zip(coefnames(fit), coef(fit)))
        for oracle in oracle_directories
            tag = "informative-scalar-$layout"
            file(kind) = joinpath(oracle, "$tag-$kind.tsv")
            rfit = first(readdlm(file("fit"), '\t', Float64; header=true))
            r_covariance = first(readdlm(file("covariance"), '\t', Float64; header=true))
            r_pred = first(readdlm(file("prediction"), '\t', Any; header=true))
            @test loglikelihood(fit) ≈ rfit[1] atol=2e-6 rtol=0
            @test nobs(fit) == rfit[2] && dof(fit) == rfit[3]
            @test fit.fit.κ ≈ rfit[4] atol=2e-3 rtol=0
            @test fit.fit.σ2 ≈ rfit[5] atol=2e-5 rtol=0
            @test maximum(abs, covariance .- r_covariance) < 2e-4
            @test length(by_key) == size(r_pred, 1)
            @test all(abs(by_key[(row[1], row[2])] - row[3]) < 2e-5 for row in eachrow(r_pred))
            @test all(abs(fixed[row[2]] - row[4]) < 2e-5 for row in eachrow(r_pred))
        end
    end
end

@testset "Unified spatial latent rank override" begin
    formula = :(value ~ 0 + response +
        spatial(0 + response | coords, mesh = mesh, mode = :latent, d = 2))
    fit = gllvm(formula, long; unit=:unit, response=:response, kernel_env=(; mesh), g_tol=1e-7)
    @test fit.fit.converged
    @test size(fit.fit.Λ) == (3, 2)
    @test dof(fit) == 10
    covariance = implied_spatial_covariance(fit)
    pred = predict(fit)
    by_key = Dict(zip(zip(pred.unit, pred.response), pred.est))
    for oracle in oracle_directories
        file(kind) = joinpath(oracle, "unified-latent-rank-two-$kind.tsv")
        rfit = first(readdlm(file("fit"), '\t', Float64; header=true))
        r_covariance = first(readdlm(file("covariance"), '\t', Float64; header=true))
        r_pred = first(readdlm(file("prediction"), '\t', Any; header=true))
        @test loglikelihood(fit) ≈ rfit[1] atol=2e-6 rtol=0
        @test nobs(fit) == rfit[2] && dof(fit) == rfit[3]
        @test maximum(abs, covariance .- r_covariance) < 2e-4
        @test length(by_key) == size(r_pred, 1)
        @test all(abs(by_key[(row[1], row[2])] - row[3]) < 3e-5 for row in eachrow(r_pred))
    end
end
