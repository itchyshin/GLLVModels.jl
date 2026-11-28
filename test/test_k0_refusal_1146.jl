# refs #1146: K = 0 (and num_lv = 0) is refused at the public entry points with a clear
# ArgumentError. Multinomial() remains the documented no-latent route; direct family fitters
# may still accept K = 0 for internal/GLM use.
using Test, GLLVModels, Random, Distributions

@testset "K = 0 refusal at public entry points (refs #1146)" begin
    rng = MersenneTwister(21)
    p, n = 4, 30
    Yc = rand(rng, 0:5, p, n)
    Yg = randn(rng, p, n)
    site = (x1 = randn(rng, n),)

    thrown(f) = try; f(); nothing; catch e; e; end
    is_k0(e, caller) =
        e isa ArgumentError &&
        startswith(e.msg, "$caller: K must be >= 1") &&
        occursin("got K = 0", e.msg)

    @testset "fit_gllvm" begin
        for (label, Y, kw) in [
            ("Poisson", Yc, (; family = Poisson())),
            ("Gaussian", Yg, (; family = Normal())),
            ("NB2", Yc, (; family = NegativeBinomial())),
            ("per-column", Yc, (; family = fill(Poisson(), p))),
        ]
            @testset "$label" begin
                @test is_k0(thrown(() -> fit_gllvm(Y; K = 0, kw...)), "fit_gllvm")
                @test is_k0(thrown(() -> fit_gllvm(Y; num_lv = 0, kw...)), "fit_gllvm")
            end
        end
    end

    @testset "fit_gaussian_gllvm" begin
        @test is_k0(thrown(() -> fit_gaussian_gllvm(Yg; K = 0)), "fit_gaussian_gllvm")
    end

    @testset "gllvm() front end" begin
        @test is_k0(thrown(() -> gllvm(@formula(y ~ 1), Yc, site; family = Poisson(), K = 0)), "gllvm")
        @test is_k0(thrown(() -> gllvm(@formula(y ~ 1 + x1), Yg, site; family = Normal(), K = 0)), "gllvm")
    end

    @testset "Multinomial still allows omitted K and accepts K = 0" begin
        Ym = reshape(rand(rng, 1:3, n), 1, n)
        @test isfinite(fit_gllvm(Ym; family = GLLVModels.Multinomial()).loglik)
        @test isfinite(fit_gllvm(Ym; family = GLLVModels.Multinomial(), K = 0).loglik)
        e = thrown(() -> fit_gllvm(Ym; family = GLLVModels.Multinomial(), K = 1))
        @test e isa ArgumentError && occursin("Multinomial v1", e.msg)
    end

    @testset "K = 1 unchanged" begin
        @test isfinite(fit_gllvm(Yc; family = Poisson(), K = 1).loglik)
        @test isfinite(fit_gaussian_gllvm(Yg; K = 1).logLik)
    end
end
