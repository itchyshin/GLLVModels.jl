using GLLVModels, DelimitedFiles, LinearAlgebra, Test
const GL = GLLVModels
const directory = only(ARGS)
reference(name) = readdlm(joinpath(directory, name), '\t', Float64)
rows = readdlm(joinpath(directory, "input.tsv"), '\t', Any)
data = (; value=Float64.(rows[:, 1]), response=String.(rows[:, 2]),
         unit=String.(rows[:, 3]), x=Float64.(rows[:, 4]), rep=Int.(rows[:, 5]))
tree = strip(read(joinpath(directory, "tree.nwk"), String))
formula = :(value ~ 0 + response + phylo_latent(1 + x | unit, d=1))
fit = gllvm(formula, data; response=:response, unit="unit", cluster=:unit,
            phylo_tree=tree, se=false, iterations=150)
fit_loglik = GL.loglikelihood(fit)
result = GL.extract_Sigma(fit; level=:phy_slope)
report = sprint(show, MIME"text/plain"(), result)
write(joinpath(directory, "fitted-print-julia.txt"), report)
open(joinpath(directory, "fitted-comparison.txt"), "w") do io
    println(io, (; fit_loglik, r_loglik=only(reference("loglik.tsv")),
        intercept_gap=maximum(abs, Matrix(result.intercept) - reference("sigma-intercept.tsv")),
        slope_gap=maximum(abs, Matrix(result.slope) - reference("sigma-slope.tsv")),
        fit.fit.iterations, fit.fit.gradient_norm))
end

@testset "Public seed-909 phylogenetic random slope" begin
    @test GL.nobs(fit) == 720
    @test GL.dof(fit) == 10
    @test GL.coefnames(fit) == ["responset1", "responset2", "responset3"]
    @test maximum(abs, GL.coef(fit) - vec(reference("theta.tsv"))[1:3]) < 1e-4
    @test fit.fit.converged
    @test fit.fit.hessian_positive_definite
    @test abs(fit_loglik - only(reference("loglik.tsv"))) < 1e-8
    @test abs(fit.fit.sigma_eps - exp(last(reference("theta.tsv")))) < 1e-5
    @test result.level === :phy_slope
    @test result.part === :total
    @test result.header == "phylo_latent"
    for (block, lambda, filename) in (
        (result.intercept, result.Lambda_intercept, "sigma-intercept.tsv"),
        (result.slope, result.Lambda_slope, "sigma-slope.tsv"))
        @test block.rownames == ["t1", "t2", "t3"]
        @test block.colnames == ("t1", "t2", "t3")
        @test maximum(abs, Matrix(block) - reference(filename)) < 1e-5
        @test Matrix(block) ≈ lambda * lambda'
        @test rank(Matrix(block); atol=1e-12) == 1
    end
    @test result.slope["t1", "t2"] == result.slope[1, 2]
    @test (fit.response, fit.unit, fit.group, fit.predictor) == (:response, :unit, :unit, :x)
    frame = GL.modelframe(fit)
    @test frame == NamedTuple{(:value, :response, :unit, :x)}(data)
    keys = collect(zip(data.unit, data.response))
    @test all(key -> count(==(key), keys) == 8, unique(keys))
    frame.x[1] = 0
    @test GL.modelframe(fit).x[1] == data.x[1]
    @test count(line -> startswith(line, "t1 "), split(report, '\n')) == 2
    @test occursin("no intercept-slope correlation", report)
    @test occursin("Sigma (intercept column)", report)
    @test occursin("Sigma (slope column)", report)
    @test occursin("0.854", report)
    @test occursin("0.538", report)
    @test GL.extract_Sigma(fit; level="phy_slope", part="shared").part === :shared
    @test_throws ArgumentError GL.extract_Sigma(fit; level=:column_slope)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree, se=true)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree, se=false, REML=true)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree, se=false, cluster=:x)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree, se=false, weights=ones(720))
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree=tree, se=false, family=GL.Poisson())
    @test_throws ArgumentError gllvm(formula, merge(data, (; x=vcat(missing,data.x[2:end])));
        response=:response, phylo_tree=tree, se=false)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + phylo_latent(1 + x | unit, d=2)),
        data; response=:response, phylo_tree=tree, se=false)
    @test_throws ArgumentError gllvm(:(responses(a,b,c) ~ 1 + phylo_latent(1 + x | unit, d=1)),
        data; phylo_tree=tree, se=false)
    @test_throws ArgumentError gllvm(formula, data; response=:response, phylo_tree="(bad:1,other:1);", se=false)
    crossed = merge(data, (; group=copy(data.unit), unit=fill("same", length(data.value))))
    @test_throws ArgumentError gllvm(
        :(value ~ 0 + response + phylo_latent(1 + x | group, d=1)), crossed;
        response=:response, phylo_tree=tree, se=false)
    core = fit.fit
    @test_throws MethodError GL.extract_Sigma(core; level=:phy_slope)
end

@testset "Reversed measured rows through formula-bound tree" begin
    numeric_labels = Dict("t1" => 2, "t2" => 10, "t3" => 11)
    reversed = map(reverse, merge(data, (; response=getindex.(Ref(numeric_labels), data.response))))
    refit = gllvm(:(value ~ 0 + response + phylo_latent(1 + x | unit, d=1, tree=tree)),
                 reversed; trait=:response, kernel_env=(; tree), se=false, iterations=150)
    table = GL.extract_Sigma(refit; level="phy_slope")
    @test GL.modelframe(refit).x == reverse(data.x)
    @test GL.modelframe(refit).value == reverse(data.value)
    @test GL.modelframe(refit).unit == reverse(data.unit)
    @test GL.modelframe(refit).response == reversed.response
    @test table.intercept.rownames == ["2", "10", "11"]
    @test GL.coefnames(refit) == ["response2", "response10", "response11"]
    @test refit.fit.converged
    @test abs(GL.loglikelihood(refit) - fit_loglik) < 1e-8
    @test maximum(abs, Matrix(table.intercept) - Matrix(result.intercept)) < 1e-6
    @test maximum(abs, Matrix(table.slope) - Matrix(result.slope)) < 1e-6
end
