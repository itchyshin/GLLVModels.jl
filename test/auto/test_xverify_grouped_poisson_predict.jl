using DelimitedFiles, GLLVModels, Test

function xverify_grouped_poisson_design(x)
    p = 3
    design = zeros(p * length(x), p + 1)
    for (site, value) in enumerate(x), trait in 1:p
        row = (site - 1) * p + trait
        design[row, trait] = 1
        design[row, end] = value
    end
    return design
end

@testset "Poisson grouped latent population prediction" begin
    directory = joinpath(@__DIR__, "..", "fixtures", "xverify_grouped_poisson_predict")
    table(name) = first(readdlm(joinpath(directory, name * ".tsv"), '\t'; header = true))
    train = table("train")
    ref_fit = table("fit")
    ref_predict = table("predict")
    groups = Int.(train[:, 1])
    x = Float64.(train[:, 2])
    Y = Matrix{Int}(permutedims(train[:, 3:5]))
    term = GroupingTerm(:unit; mode = :latent, rank = 1)
    fit = fit_gllvm(Y; family = GLLVModels.Poisson(), grouping = [term], unit = groups,
                    X = xverify_grouped_poisson_design(x), iterations = 400, g_tol = 1e-7)

    observed_keys = [(Int(ref_predict[row, 1]), String(ref_predict[row, 2])) for row in axes(ref_predict, 1)]
    observations = unique(first.(observed_keys))
    traits = ["t1", "t2", "t3"]
    expected_keys = [(observation, trait) for observation in observations for trait in traits]
    @test observed_keys == expected_keys
    @test length(expected_keys) == length(unique(expected_keys)) == 12
    x_new = Float64.(ref_predict[1:3:end, 3])
    @test repeat(x_new; inner = 3) == Float64.(ref_predict[:, 3])
    estimated = vec(predict(fit, xverify_grouped_poisson_design(x_new); type = :response))
    reference = Float64.(ref_predict[:, 4])
    gap = abs.(estimated .- reference)
    bound = 1e-6 .+ 1e-4 .* max.(abs.(estimated), abs.(reference))
    @test ref_fit[1, 2] == 0
    @test fit.converged
    @test abs(fit.loglik - ref_fit[1, 1]) <= 1e-6
    @test maximum(gap ./ bound) <= 1
end
