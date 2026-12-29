using DelimitedFiles, GLLVModels, Test

@testset "Gaussian source prediction retains fitted rows and newdata keys" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    rows, headers = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    cols = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(rows))))
    wide = merge(cols, (; x=Float64.(cols.x), cluster=string.(cols.cluster)))
    tree = strip(read(joinpath(assets, "phylo-intercept-tree.newick"), String))
    fit = gllvm(:(responses(a,b,c,d) ~ 1 + shared(x) + phylo_dep(1|cluster,tree=tree,rho=.55)),
                wide; unit=:unit, kernel_env=(; tree))
    @test fit.converged
    conditional = predict(fit; format=:table)
    fixed = fit.mean_design * fit.beta
    @test fitted(fit; re_form=:zero) == fixed
    @test fitted(fit) == conditional.est
    @test keys(conditional) == (:unit, :cluster, :response, :est)
    @test conditional.response[1:4] == ["a", "b", "c", "d"]
    @test conditional.unit[1:4] == fill(first(wide.unit), 4)

    grid = (unit=[3, 1, 2], cluster=[wide.cluster[1], "unmeasured", "outside"],
            response=["a", "a", "a"], x=[wide.x[1], missing, wide.x[1]])
    predicted = predict(fit, grid; format=:table)
    @test predicted.unit == grid.unit
    @test ismissing(predicted.est[2])
    @test predicted.est[1] ≈ conditional.est[1] atol=1e-13 rtol=0
    @test predicted.est[3] ≈ fixed[1] atol=1e-13 rtol=0
    legacy_grid = (unit=grid.unit, cluster=grid.cluster, trait=grid.response, x=grid.x)
    @test isequal(predict(fit, legacy_grid), predicted.est)
    @test_throws ArgumentError predict(fit, merge(grid, (; response=fill("unseen", 3))))
    @test_throws ArgumentError predict(fit, grid; se_fit=true)
    se = predict(fit; se_fit=true)
    @test se.est == conditional.est
    @test length(se.se_fit) == 256 && all(>(0), se.se_fit)
    r_summary = fitted(fit; format=:r_table, var"se.fit"=true)
    @test r_summary.trait == conditional.response
    @test r_summary.est == conditional.est
    @test r_summary.var"se.fit" == se.se_fit
    @test_throws ArgumentError predict(fit; re_form=:all, var"re.form"=:zero)
    @test_throws ArgumentError predict(fit; se_fit=false, var"se.fit"=false)

    legacy_fit = GaussianSourcesFit(fit.beta, fit.sigma_eps, fit.trait_covariances, fit.sources,
        fit.parameters, fit.loglik, fit.converged, fit.gradient_norm, fit.hessian_min_eigenvalue,
        fit.hessian_positive_definite, fit.iterations, fit.stopping_reason, fit.observations,
        fit.residual_fixed, fit.mean_design, fit.response_shape, fit.coefficient_names, fit.optimizer_info)
    @test predict(legacy_fit; re_form=:zero) == fixed
    @test_throws ArgumentError fitted(legacy_fit)
    @test_throws ArgumentError predict(legacy_fit; re_form=:zero, se_fit=true)
end

@testset "Gaussian source prior fits keep point prediction eligibility" begin
    y = [0.8 -0.25 0.6; -0.1 -0.8 0.5; 0.35 0.6 -0.2]
    kernel = [1.0 0.2 0.1; 0.2 1.0 0.3; 0.1 0.3 1.0]
    sources = [SourceCovariance(kernel; groups=1:3, rank=1, unique=true)]
    priors = [(prior="normal(0, 1)", class="fixef", coef="t1", dpar="mu", scale="link")]
    fit = fit_gaussian_sources(y; sources, priors, coefficient_names=[:t1, :t2, :t3],
                               sigma_eps_fixed=0.2, iterations=0)
    @test fitted(fit) == fitted(fit.fit)
    @test predict(fit; se_fit=false) == predict(fit.fit)
    @test_throws ArgumentError predict(fit; se_fit=true)
    @test_throws ArgumentError fitted(fit; var"se.fit"=true)
end
