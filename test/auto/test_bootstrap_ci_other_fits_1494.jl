using GLLVModels, Test, Random
using Distributions: Poisson

# bootstrap_ci on a fit type without a route of its own was a raw MethodError. It is now an
# ArgumentError that names the call to use (issue 1494). The routes that exist (Gaussian,
# ZIP / ZINB with `Y`, temporal) must keep their own methods.
@testset "bootstrap_ci on other fit types (#1494)" begin
    argerr(f) = (e = try f() catch err; err end; e isa ArgumentError ? e.msg : e)
    rng = MersenneTwister(602)
    Y = rand(rng, Poisson(2), 4, 50)

    @testset "Poisson: both call forms point to confint" begin
        fit = fit_poisson_gllvm(Y; K = 1, iterations = 80)
        for f in (() -> bootstrap_ci(fit; y = Y, n_boot = 10, seed = 1),
                  () -> bootstrap_ci(fit, Y; n_boot = 10, seed = 1),
                  () -> bootstrap_ci(fit))
            m = argerr(f)
            @test m isa String
            @test m isa String && occursin("PoissonFit", m) &&
                  occursin("confint(fit, Y; method = :bootstrap", m)
        end
        # The call the message names runs.
        ci = confint(fit, Y; method = :bootstrap, n_boot = 12, seed = 1)
        @test ci.method === :bootstrap
    end

    @testset "a fit with no bootstrap intervals is not sent to method = :bootstrap" begin
        fit = fit_roweffect_gllvm(Y; family = Poisson(), K = 1)
        m = argerr(() -> bootstrap_ci(fit, Y))
        @test m isa String
        @test m isa String && occursin("no bootstrap", m) && occursin("method = :wald", m) &&
              !occursin("method = :bootstrap", m)
        @test_throws Exception confint(fit, Y; method = :bootstrap, n_boot = 12)
    end

    @testset "ZIP: bootstrap_ci(fit, Y) still runs; without Y the message asks for it" begin
        Yz = rand(rng, 0:3, 4, 50)
        fit = fit_zip_gllvm(Yz; K = 1, iterations = 60)
        a = bootstrap_ci(fit, Yz; parm = "betac[1]", n_boot = 12, seed = 2)
        b = confint(fit, Yz; method = :bootstrap, parm = "betac[1]", n_boot = 12, seed = 2)
        @test a.method === :bootstrap
        @test isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
        m = argerr(() -> bootstrap_ci(fit; y = Yz, n_boot = 12))
        @test m isa String
        @test m isa String && occursin("bootstrap_ci(fit, Y;", m)
    end

    @testset "the other methods are still the ones called" begin
        refuse = which(bootstrap_ci, Tuple{PoissonFit})
        M = Matrix{Int}
        for T in (ZIPFit, ZINBFit)
            @test which(bootstrap_ci, Tuple{T, M}) !== refuse
        end
        @test which(bootstrap_ci, Tuple{GllvmFit}) !== refuse
        temporal = GLLVModels.TemporalGaussianFit
        @test which(bootstrap_ci, Tuple{temporal}) !== refuse
        @test which(bootstrap_ci, Tuple{temporal, M}) !== refuse
        yg = randn(rng, 4, 40)
        g = bootstrap_ci(fit_gaussian_gllvm(yg; K = 1); y = yg, n_boot = 12, seed = 1)
        @test length(g.lower) == length(g.term)
    end
end
