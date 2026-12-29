using DelimitedFiles, GLLVModels, Test

@testset "Gaussian relationship designs from the ordinary public API" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    rows, header = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
    wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
    tree = strip(read(joinpath(assets, "phylo-intercept-tree.newick"), String))
    fit = gllvm(:(responses(a,b,c,d) ~ 1 + shared(x) + phylo_dep(1|cluster,tree=tree,rho=.55)),
                wide; unit=:unit, kernel_env=(; tree))
    @test fit.converged
    frame = modelframe(fit)
    design = modelmatrix(fit)
    @test frame.x == repeat(wide.x; inner=4)
    @test design * coef(fit) == fitted(fit; re_form=:zero)
    @test keys(modelframe(fit; format=:r_table)) == (Symbol(".y_wide_"), :trait, :x)
    @test dof_residual(fit) == nobs(fit) - dof(fit) == 240
    @test_throws ArgumentError modelframe(fit; format=:matrix)

    first_x, first_value, first_design = first(frame.x), first(frame.value), first(design)
    wide.x[1] = 100.0
    frame.x[1] = 200.0
    frame.value[1] = 300.0
    design[1, 1] = 400.0
    @test first(modelframe(fit).x) == first_x
    @test first(modelframe(fit).value) == first_value
    @test first(modelmatrix(fit)) == first_design

    legacy_fit = GaussianSourcesFit(fit.beta, fit.sigma_eps, fit.trait_covariances, fit.sources,
        fit.parameters, fit.loglik, fit.converged, fit.gradient_norm, fit.hessian_min_eigenvalue,
        fit.hessian_positive_definite, fit.iterations, fit.stopping_reason, fit.observations,
        fit.residual_fixed, fit.mean_design, fit.response_shape, fit.coefficient_names, fit.optimizer_info)
    @test modelmatrix(legacy_fit) == modelmatrix(fit)
    @test dof_residual(legacy_fit) == dof_residual(fit)
    @test_throws ArgumentError modelframe(legacy_fit)
end
