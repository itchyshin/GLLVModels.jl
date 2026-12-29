using DelimitedFiles, GLLVModels, Test

data_file, oracle_files... = ARGS
cells = first(readdlm(data_file, '\t', Any; header=true))
data = (series=String.(cells[:,1]), occasion=Float64.(cells[:,2]),
        response=String.(cells[:,3]), value=Float64.(cells[:,4]))
bar = :(0 + response | series)
run(term, data) = gllvm(@formula(value ~ 0 + response), data;
                        temporal=term, response=:response, unit=:series)


@testset "Ordinary Gaussian AR1 persistence profile" begin
    independent = run(temporal_indep(bar; time=:occasion), data)
    profile = profile_temporal(independent; level=0.90, ystep=0.5)
    @test independent.converged
    @test keys(profile) == (:estimate, :lower, :upper)
    @test all(isfinite, values(profile))
    @test profile.lower < profile.estimate < profile.upper
    dependent = run(temporal_dep(bar; time=:occasion), data)
    @test_throws "temporal_indep" profile_temporal(dependent)
    for oracle in oracle_files
        rows, header = readdlm(oracle, '\t', Float64; header=true)
        @test vec(header) == String.(collect(keys(profile)))
        @test abs(profile.estimate - rows[1,1]) <= 1e-6
        @test maximum(abs, atanh.(Float64[profile.lower,profile.upper] ./ (1 - 1e-6)) .-
                            atanh.(rows[1,2:3] ./ (1 - 1e-6))) <= 1e-4
        println("R endpoints ", rows[1,2:3], " Julia endpoints ", (profile.lower,profile.upper))
    end
end
