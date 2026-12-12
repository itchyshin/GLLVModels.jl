using DelimitedFiles, GLLVModels, Test

@testset "Gaussian phylo latent fixed-effect newdata prediction" begin
    directory = joinpath(@__DIR__, "..", "fixtures", "xverify_phylo_predict")
    tab(file) = first(readdlm(joinpath(directory, file * ".csv"), ','; header = true))
    training = tab("data")
    newdata = tab("newdata")
    reference = tab("r_prediction")
    r_loglik, r_convergence, r_pdhess, r_gradient, r_sha = only(eachrow(tab("r_fit")))

    traits = ["tr1", "tr2", "tr3"]
    obs = unique(String.(training[:, 1]))
    new_obs = unique(String.(newdata[:, 2]))
    p, n = length(traits), length(obs)
    @test n == 108
    @test length(new_obs) == 5
    @test [(row[1], row[3]) for row in eachrow(training)] ==
          [(label, trait) for label in obs for trait in traits]
    new_keys = [(label, trait) for label in new_obs for trait in traits]
    @test [(row[2], row[1]) for row in eachrow(newdata)] == new_keys
    @test [(row[1], row[2]) for row in eachrow(reference)] == new_keys
    @test r_sha == "0e60c077003aec9b3b138ace1e6bfd416ac72031"
    @test r_convergence == 0
    @test string(r_pdhess) in ("true", "TRUE")
    @test isfinite(r_gradient)

    function design(x)
        X = zeros(p, length(x) ÷ p, p + 1)
        for observation in axes(X, 2), trait in 1:p
            X[trait, observation, trait] = 1
            X[trait, observation, end] = x[(observation - 1) * p + trait]
        end
        return X
    end

    Y = reshape(Float64.(training[:, 5]), p, n)
    species = String.(training[1:p:end, 2])
    @test String.(training[:, 2]) == repeat(species; inner = p)
    tree = strip(read(joinpath(directory, "tree.nwk"), String))
    fit = fit_phylo_latent_gllvm(Y, species; d = 1, tree = tree, unique = false,
                                X = design(Float64.(training[:, 4])))
    @test fit.converged
    @test abs(fit.loglik - r_loglik) <= 1e-6

    prediction = predict(fit, design(Float64.(newdata[:, 3])); type = :response)
    @test size(prediction) == (p, length(new_obs))
    estimate = vec(prediction)
    expected = Float64.(reference[:, 3])
    bound = 1e-6 .+ 1e-4 .* max.(abs.(estimate), abs.(expected))
    @test maximum(abs.(estimate .- expected) ./ bound) <= 1
end
