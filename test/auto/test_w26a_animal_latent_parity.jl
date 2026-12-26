module TestW26AAnimalLatentParity

using Test
using Random
using Distributions: Normal, Poisson, Binomial
using GLLVModels: fit_animal_latent_gllvm, augmented_phy, IdentityLink, LogLink

@testset "animal latent rank, family and link" begin
    Y = randn(Random.Xoshiro(2601), 4, 24)
    A = [1.0 0.2 0.0 0.0
         0.2 1.0 0.0 0.0
         0.0 0.0 1.0 0.5
         0.0 0.0 0.5 1.0]
    fit = fit_animal_latent_gllvm

    @testset "Gaussian names preserve the positional fit" begin
        ref = fit(Y, A, 1; family = Normal(), link = IdentityLink(), iterations = 2)
        named = fit(Y, A; family = " Gaussian ", link = :identity, iterations = 2)
        @test named.model.K == named.model.K_phy == 1
        @test isfinite(ref.logLik)
        @test named.logLik ≈ ref.logLik atol = 1e-10

        full = fit(Y, A, 4; link = nothing, iterations = 2)
        kw = fit(Y, A; d = 4, family = :gaussian, link = " Identity ", iterations = 2)
        @test kw.model.K_phy == 4
        @test isfinite(full.logLik)
        @test kw.logLik ≈ full.logLik atol = 1e-10
    end

    @testset "unsupported families and links" begin
        for (name, marker) in (("poisson", Poisson()), ("binomial", Binomial()))
            for family in (name, Symbol(name), marker)
                @test_throws "only the Gaussian family is supported; got $(nameof(typeof(marker)))" fit(Y, A, 1; family = family)
            end
        end
        for family in (:unknown, "", nothing, 1)
            @test_throws ArgumentError fit(Y, A, 1; family = family)
        end
        for link in ("log", :logit, LogLink(), "", :unknown, 1, missing)
            @test_throws ArgumentError fit(Y, A; family = :normal, link = link)
        end
    end

    @testset "rank and input guards" begin
        for d in (-1, 0, 5, true)
            @test_throws ArgumentError fit(Y, A, d)
            @test_throws ArgumentError fit(Y, A; d = d)
        end
        for d in (1.5, "1", nothing)
            @test_throws ArgumentError fit(Y, A; d = d)
        end
        @test_throws ArgumentError fit(Y, A, 1; d = 2)
        @test_throws ArgumentError fit(Y, A; num_lv = 1)
        @test_throws ArgumentError fit(Y, A; unique = true)
        @test_throws ArgumentError fit(Y, A[:, 1:3], 1)
        @test_throws ArgumentError fit(Y, A[1:3, 1:3]; d = 1)
        for bad in (Inf, -Inf, NaN, missing)
            B = Matrix{Union{Missing,Float64}}(A)
            B[2, 3] = bad
            @test_throws ArgumentError fit(Y, B, 1)
            @test_throws ArgumentError fit(Y, B; d = 4, Σ_animal = A)
        end
        phy = augmented_phy("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);")
        @test_throws ArgumentError fit(Y, phy, 1)
        @test_throws ArgumentError fit(Y, phy; d = 1)
    end
end

end
