# Generate one deterministic exposure fixture, or compare it to the R result.
using DelimitedFiles, Distributions, GLLVModels, Random, Test

mode, directory = ARGS
labels = ["a", "b", "c", "d"]

if mode == "generate"
    rng = MersenneTwister(122606)
    p, n = length(labels), 100
    exposure = [0.5 * sin(i / 8) for i in 1:n]
    changed = exposure .+ [0.28 + 0.18 * cos(i / 13) for i in 1:n]
    means = exp.(log.([4.0, 4.5, 3.0, 4.0]) .+
                 [0.65, -0.55, 0.45, 0.75] * randn(rng, n)' .+ exposure')
    counts = rand.(Ref(rng), Poisson.(means))
    mkpath(directory)
    open(joinpath(directory, "counts.csv"), "w") do io
        println(io, "unit,response,value,log_exposure,replacement")
        for j in 1:n, i in 1:p
            println(io, j, ',', labels[i], ',', counts[i, j], ',', exposure[j], ',', changed[j])
        end
    end
elseif mode == "compare"
    data, header = readdlm(joinpath(directory, "counts.csv"), ',', Any; header = true)
    @assert vec(header) == ["unit", "response", "value", "log_exposure", "replacement"]
    table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
    p, n = length(labels), length(unique(table.unit))
    Y = reshape(table.value, p, n)
    offset = reshape(Float64.(data[:, 4]), p, n)
    changed = reshape(Float64.(data[:, 5]), p, n)
    r, names = readdlm(joinpath(directory, "r-rows.csv"), ',', Any; header = true)
    response_index = Dict(label => i for (i, label) in enumerate(labels))
    keys = [(response_index[label], unit) for (unit, label) in eachrow(r[:, 1:2])]
    aligned(x) = [x[i, j] for (i, j) in keys]

    @testset "Poisson exposure fit and prediction at retained units" begin
        @test vec(names) == ["unit", "response", "link", "mean", "replacement_link"]
        @test length(unique(keys)) == p * n
        @test table.unit == repeat(1:n; inner = p)
        @test table.response == repeat(labels, n)
        fit = gllvm(@formula(value ~ 1), table; family = Poisson(), K = 1,
                    response = :response, unit = :unit, offset)
        legacy = fit_poisson_gllvm(Y; K = 1, offset)
        wide = (unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
        formula = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
        quoted = gllvm(formula, wide; family = Poisson(), unit = :unit, offset)
        @test fit.converged && legacy.converged && quoted.converged
        @test fit.offset == legacy.offset == quoted.offset == offset
        @test loglikelihood(fit) == loglikelihood(legacy) == loglikelihood(quoted)
        @test loglikelihood(fit) ≈ only(readdlm(joinpath(directory, "r-loglik.txt"))) rtol = 1e-6
        old = predict(fit, Y; type = :link, modes = :training)
        means = predict(fit, Y; type = :response, modes = :training)
        new = predict(fit, Y; type = :link, modes = :training, offset = changed)
        refit = predict(fit, Y; type = :link, modes = :refit, offset = changed)
        @test new ≈ old .+ changed .- offset
        @test any(abs.(refit .- new) .> 1e-3)
        @test predict(fit, Y; offset = changed) == exp.(refit)
        @test_throws ArgumentError predict(fit, Y[:, 1:(n - 1)])
        for (matrix, col) in ((old, 3), (means, 4), (new, 5))
            difference = maximum(abs.(aligned(matrix) .- r[:, col]))
            @info "Maximum absolute exposure prediction difference" quantity = names[col] difference
            @test all(isapprox.(aligned(matrix), r[:, col]; atol = 1e-4, rtol = 1e-4))
        end
    end
else
    error("Choose generate or compare.")
end
