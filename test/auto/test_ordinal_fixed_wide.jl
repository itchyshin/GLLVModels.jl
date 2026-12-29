using DelimitedFiles, GLLVModels, Test

@testset "Wide fixed ordinal formulas" begin
    wide = (; unit=1:12, a=repeat([1, 2], 6), b=repeat([1, 2, 3], 4))
    Y = permutedims(hcat(wide.b, wide.a))
    long = (; unit=repeat(wide.unit; inner=2),
            response=repeat(["a", "b"], 12), value=vec(Y[[2, 1], :]))
    formula = :(responses(b, a) ~ 1)
    for family in (ordinal_probit(), ordinal_logit())
        fit = gllvm(formula, wide; family, unit=:unit)
        long_fit = gllvm(@formula(value ~ 1), long; family, response=:response, unit=:unit, K=0)
        @test fit.converged
        @test fit.C == [3, 2]
        @test loglikelihood(fit) ≈ loglikelihood(long_fit) atol=1e-9
        @test predict(fit, Y; type=:link) ≈
              predict(long_fit, Y[[2, 1], :]; type=:link)[[2, 1], :] atol=1e-7
        cuts = extract_cutpoints(fit, Y; response_names=["b", "a"])
        @test cuts.response == ["b"]
        @test all(isfinite, cuts.tau_se)
        alias = gllvm(:(traits(b, a) ~ 1), wide; family, unit=:unit)
        @test loglikelihood(alias) == loglikelihood(fit)
    end
    @test_throws ArgumentError gllvm(formula, wide; family=ordinal_probit(), unit=:unit, weights=ones(12))
    @test_throws ArgumentError gllvm(formula, merge(wide, (; a=wide.a .- 1));
                                     family=ordinal_probit(), unit=:unit)
    @test_throws ArgumentError gllvm(formula, merge(wide, (; a=wide.a ./ 2));
                                     family=ordinal_probit(), unit=:unit)
    @test_throws ArgumentError gllvm(:(responses(b, a) ~ 1 + latent(1 | unit, unique=true)),
                                     wide; family=ordinal_probit(), unit=:unit)
    @test_throws ArgumentError gllvm(formula, wide; family=ordinal_probit(),
                                     unit=:unit, integration=:aghq)
end

@testset "Wide latent ordinal formulas" begin
    input = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "ordinal-latent-measurements.csv")
    raw, _ = readdlm(input, ',', Int; header=true)
    wide = (; unit=raw[:, 1], c=raw[:, 2], a=raw[:, 3], b=raw[:, 4])
    formula = :(responses(c, a, b) ~ 1 + latent(1 | unit, d=1, unique=false))
    native = gllvm(formula, wide; unit=:unit, family=ordinal_probit())
    explicit = gllvm(formula, wide; unit=:unit, family=ordinal_probit(), integration=:laplace)
    @test native.converged && explicit.converged
    @test native.C == [4, 4, 3]
    @test size(native.Λ) == (3, 1)
    @test loglikelihood(native) == loglikelihood(explicit)
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, family=ordinal_probit(),
                                     integration=missing)
end
