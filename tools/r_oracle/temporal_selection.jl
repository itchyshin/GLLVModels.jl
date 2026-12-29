using DelimitedFiles, GLLVModels, Test

data_file, oracle_files... = ARGS
cells = first(readdlm(data_file, '\t', Any; header=true))
data = (series=String.(cells[:,1]), occasion=Float64.(cells[:,2]),
        response=String.(cells[:,3]), value=Float64.(cells[:,4]))
bar = :(0 + response | series)
run(term, data) = gllvm(@formula(value ~ 0 + response), data;
                        temporal=term, response=:response, unit=:series)

@testset "Ordinary Gaussian temporal AIC comparison" begin
    independent_term = temporal_indep(bar; time=:occasion)
    latent = run(temporal_latent(bar; time=:occasion, d=1, unique=true), data)
    independent = run(independent_term, data)
    dependent = run(temporal_dep(bar; time=:occasion), data)
    comparison = compare_temporal(; latent, independent, dependent)
    @test keys(comparison) == (:model, :logLik, :df, :AIC, :convergence)
    @test comparison.model == ["latent", "independent", "dependent"]
    @test comparison.convergence == [0, 0, 0]
    @test comparison.AIC ≈ -2 .* comparison.logLik .+ 2 .* comparison.df atol=1e-10 rtol=0
    @test_throws "at least two named" compare_temporal(; latent)
    reversed = run(independent_term, map(reverse, data))
    @test_throws "identical response rows and ordering" compare_temporal(; latent, reversed)
    for oracle in oracle_files
        rows, header = readdlm(oracle, '\t', Any; header=true)
        @test vec(header) == String.(collect(keys(comparison)))
        @test rows[:,1] == comparison.model
        @test Float64.(rows[:,2]) ≈ comparison.logLik atol=2e-6 rtol=0
        @test Int.(rows[:,3]) == comparison.df
        @test Float64.(rows[:,4]) ≈ comparison.AIC atol=4e-6 rtol=0
        @test Int.(rows[:,5]) == comparison.convergence
    end
end
