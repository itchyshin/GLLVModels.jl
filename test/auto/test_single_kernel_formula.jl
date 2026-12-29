using DelimitedFiles, Distributions, GLLVModels, Test

@testset "Single-kernel public Gaussian formulas" begin
    dir = joinpath(@__DIR__, "..", "fixtures")
    input = readdlm(joinpath(dir, "cross_lineage_p1_data.csv"), ',', Any; skipstart = 1)
    K, names = readdlm(joinpath(dir, "cross_lineage_p1_K.csv"), ',', Float64; header = true)
    labels = String.(vec(names))
    Y = reshape(Float64.(input[:, 4]), 4, :)
    groups = String.(input[1:4:end, 3])
    units = Int.(input[1:4:end, 1])
    wide = (; unit = units, cluster = groups, a = Y[1,:], b = Y[2,:], c = Y[3,:], d = Y[4,:])
    formula = :(responses(a, b, c, d) ~ 1 + kernel_latent(cluster, K, 3, "cross"))
    options = (; kernel_env = (; K), kernel_labels = labels, unit = :unit,
               g_tol = 1e-8, iterations = 2000)
    fit = gllvm(formula, wide; options...)
    @test fit.converged && fit.hessian_positive_definite
    @test only(fit.sources).name === :cross
    @test only(fit.sources).rank == 3
    @test only(fit.sources).covariance == K

    reverse_ids = reverse(eachindex(labels))
    reordered = merge(options, (; kernel_labels = labels[reverse_ids],
                                 kernel_env = (; K = K[reverse_ids, reverse_ids])))
    reordered_fit = gllvm(formula, wide; reordered...)
    @test reordered_fit.converged
    @test reordered_fit.loglik ≈ fit.loglik atol = 1e-8 rtol = 0
    @test only(reordered_fit.trait_covariances) ≈ only(fit.trait_covariances) atol = 1e-6 rtol = 0

    labels_too_short = merge(options, (; kernel_labels = labels[1:end-1]))
    bad_labels = merge(options, (; kernel_labels = fill("x", size(K, 1))))
    absent = merge(options, (; kernel_labels = [labels[1:end-1]; "other"]))
    @test_throws DimensionMismatch gllvm(formula, wide; labels_too_short...)
    @test_throws ArgumentError gllvm(formula, wide; bad_labels...)
    @test_throws ArgumentError gllvm(formula, wide; absent...)
    @test_throws ArgumentError gllvm(formula, wide; options..., weights = ones(length(units)))
    @test_throws ArgumentError gllvm(formula, wide; options..., offset = 1)
    @test_throws ArgumentError gllvm(formula, wide; options..., family = Poisson())
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d) ~ 1 +
        kernel_indep(cluster, K; rho = 1.2)), wide; options...)
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d) ~ 1 +
        kernel_latent(cluster, K; rho = nothing)), wide; options...)
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d) ~ 1 +
        kernel_dep(cluster, K; K = K)), wide; options...)

    long = (; unit = Int.(input[:, 1]), response = String.(input[:, 2]),
             cluster = String.(input[:, 3]), value = Float64.(input[:, 4]))
    edited = copy(long.cluster)
    edited[1] = last(labels)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + kernel_latent(cluster, K)),
                                     merge(long, (; cluster = edited)); options...)
end
