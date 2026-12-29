using DelimitedFiles, GLLVModels, Test

@testset "Replace the R Gaussian matrix helper with ordinary Julia gllvm" begin
    out = only(ARGS)
    read_table(file) = readdlm(joinpath(out, file * ".tsv"), '\t'; header=true)
    raw, labels = read_table("data")
    names = Tuple(Symbol.(vec(labels)[2:end]))
    data = (; unit=String.(raw[:, 1]), NamedTuple{names}(Tuple(eachcol(Float64.(raw[:, 2:end]))))...)
    fit = gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | unit, d=1, unique=true)), data; unit=:unit)
    expected, _ = read_table("fit")
    @test fit.fit.converged
    @test nobs(fit) == expected[1, 1]
    @test loglikelihood(fit) ≈ expected[1, 2] atol=1e-7 rtol=0
    @test fit.fit.fixed_residual_sd ≈ expected[1, 3] atol=1e-15 rtol=0
    coefficients, _ = read_table("coef")
    @test string.(collect(names)) == fit.traits == coefficients[:, 1]
    beta = coef(fit)
    @test maximum(abs, beta - Float64.(coefficients[:, 2])) <= 2e-6
    @test length(beta) == length(names)
    beta[1] = 0
    @test coef(fit)[1] ≈ coefficients[1, 2] atol=2e-6 rtol=0
    covariance, covariance_names = read_table("covariance")
    @test vec(covariance_names) == fit.traits
    fitted_covariance = Matrix(extract_Sigma(fit; level=:unit, part=:total, link_residual=:none).Sigma)
    @test maximum(abs, fitted_covariance - Float64.(covariance)) <= 5e-6
end
