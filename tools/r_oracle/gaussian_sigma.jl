# Usage: julia --startup-file=no --project=ENV gaussian_sigma.jl matched-gaussian.csv matched-vp.csv
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

const SigmaR = GLLVModels.R
fixtures = copy(ARGS)
@test length(fixtures) == 2

function read_fixture(name)
    values, header = readdlm(name, ',', Float64; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(values)))
end

@testset "Qualified one-tier Gaussian covariance" begin
    for with_unique in (false, true)
        file = fixtures[1 + Int(with_unique)]
        recipe = with_unique ?
            :(traits(a, b, c, d) ~ 1 + latent(1 | id, unique = true)) :
            :(traits(a, b, c) ~ 1 + latent(1 | id, unique = false))
        data = read_fixture(file)
        fit = SigmaR.gllvm(recipe, data; unit = "id")
        @test fit.fit.converged
        total = SigmaR.extract_Sigma(fit)
        shared = SigmaR.extract_Sigma(fit; part = "shared")
        unique_part = SigmaR.extract_Sigma(fit; part = "unique")
        @test keys(total) == (:Sigma, :R, :level, :part, :note)
        @test keys(shared) == (:Sigma, :level, :part, :note)
        @test keys(unique_part) == (:s, :level, :part, :note)
        @test length(total.note) == Int(!with_unique)
        @test total.Sigma.rownames == fit.traits
        @test total.Sigma.colnames == Tuple(fit.traits)
        @test Matrix(total.Sigma) ≈ Matrix(shared.Sigma) + Diagonal(unique_part.s)
        @test SigmaR.extract_Sigma(fit; part = "psi") == unique_part
        @test SigmaR.extract_Sigma(fit; link_residual = "none") == total
        @test SigmaR.extract_Sigma(fit; level = "unit_obs") === nothing
        @test_throws ArgumentError SigmaR.extract_Sigma(fit; level = "phy")
        @test_throws ArgumentError SigmaR.extract_Sigma(fit; part = "incorrect")
        @test_throws ArgumentError SigmaR.extract_Sigma(fit; link_residual = "incorrect")
        if with_unique
            residual_variance = abs2(fit.fit.fixed_residual_sd)
            @test unique_part.s["a"] == fit.fit.ψ²[1]
            @test fit.fit.φ² .- diag(Matrix(total.Sigma) - Matrix(shared.Sigma)) ≈
                  fill(residual_variance, length(fit.traits)) atol = 1e-12
            r_total = [1.112496014144763 0.629998533058746 -0.584999196864268 0.450000794177715;
                       0.629998533058746 0.849996865001935 -0.454999717866303 0.350000881177242;
                       -0.584999196864268 -0.454999717866303 0.624997798942646 -0.325001128806406;
                       0.450000794177715 0.350000881177242 -0.325001128806406 0.739999405351011]
            @test maximum(abs, Matrix(total.Sigma) - r_total) < 1e-5
        else
            @test all(iszero, unique_part.s)
            r_total = [0.951612611829320 0.808691790258696 -0.696784385580977;
                       0.808691790258696 0.687235965036907 -0.592135712783986;
                       -0.696784385580977 -0.592135712783986 0.510195508081958]
            @test maximum(abs, Matrix(total.Sigma) - r_total) < 1e-4
        end
    end
end
