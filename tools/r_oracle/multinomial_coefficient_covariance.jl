using CategoricalArrays, DelimitedFiles, GLLVModels, LinearAlgebra, StatsModels, Test

read_table(file) = readdlm(file, '\t'; skipstart = 1)

@testset "Multinomial fixed-effect coefficient and covariance order" begin
    @test length(ARGS) == 4
    for (input, directory, selector) in ((ARGS[1], ARGS[2], :trait), (ARGS[3], ARGS[4], :response))
        raw = read_table(input)
        unit = Int.(raw[:, 1])
        value = categorical(Union{Missing,String}[u == 29 ? missing : String(v)
                                                    for (u, v) in zip(unit, raw[:, 3])];
                            levels = ["frugivore", "insectivore", "granivore", "unused"])
        bill = Float64.(raw[:, 4])
        beak = sin.(eachindex(unit) .* 0.51)
        habitat = categorical(repeat(["low land", "forest", "edge"], length(unit) ÷ 3);
                              levels = ["edge", "forest", "low land"])
        table = merge((; unit, value, bill, beak, habitat), NamedTuple{(selector,)}((String.(raw[:, 2]),)))
        for (design, formula) in (("intercept", @formula(value ~ 1)),
                                   ("numeric", @formula(value ~ 1 + bill + beak)),
                                   ("categorical", @formula(value ~ 1 + bill + habitat))),
            policy in ("drop", "include"), se in (true, false)
            baseline = policy == "drop" ? nothing : "granivore"
            prefix = join((design, policy, se ? "se" : "no-se"), "-")
            fit = gllvm(formula, table; response = selector, unit = :unit,
                        family = multinomial(; baseline), missing = miss_control(response = policy), se)
            ref = read_table(joinpath(directory, prefix * "-coef.tsv"))
            estimates = coef(fit)
            names = String.(ref[:, 1])
            @test fit.fit.converged
            @test coefnames(fit) == estimates.names == names
            @test maximum(abs, collect(estimates) .- Float64.(ref[:, 2])) < 5e-6
            @test estimates[first(names)] == estimates[1]
            if se
                for (metric, corr) in (("cov", false), ("corr", true))
                    cov_ref = read_table(joinpath(directory, prefix * "-" * metric * ".tsv"))
                    output = vcov(fit; corr)
                    @test output.rownames == names
                    @test collect(output.colnames) == names
                    @test isapprox(vec(Matrix(output)), Float64.(cov_ref[:, 3]); atol = 5e-6, rtol = 0)
                    @test output[names[2], names[1]] == output[2, 1]
                end
                V = Matrix(vcov(fit))
                @test all(diag(V) .> 0)
                @test stderror(fit).names == names
                @test collect(stderror(fit)) ≈ sqrt.(diag(V))
            else
                @test_throws ArgumentError vcov(fit)
                @test_throws ArgumentError stderror(fit)
                restored = standard_errors(fit)
                ref = read_table(joinpath(directory, prefix * "-restored.tsv"))
                @test coef(restored) == estimates
                @test predict(restored) == predict(fit)
                @test vcov(restored).rownames == names
                @test isapprox(vec(Matrix(vcov(restored))), Float64.(ref[:, 3]); atol = 5e-6, rtol = 0)
                @test standard_errors(restored) === restored
                @test_throws ArgumentError vcov(fit)
            end
        end
    end
end
