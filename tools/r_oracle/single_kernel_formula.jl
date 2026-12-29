using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
function read_table(name)
    values, header = readdlm(joinpath(out, name), ',', Any; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(values)))
end
raw_wide = read_table("wide.csv")
wide = (; unit = Int.(raw_wide.unit), cluster = String.(raw_wide.cluster),
        x = Float64.(raw_wide.x), a = Float64.(raw_wide.a), b = Float64.(raw_wide.b),
        c = Float64.(raw_wide.c), d = Float64.(raw_wide.d))
raw_long = read_table("long.csv")
long = (; unit = Int.(raw_long.unit), cluster = String.(raw_long.cluster),
        x = Float64.(raw_long.x), response = String.(raw_long.trait), value = Float64.(raw_long.value))
K, header = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
kernel_labels = String.(vec(header))
options = (; unit = :unit, kernel_env = (; K), kernel_labels, g_tol = 1e-8, iterations = 2000)
terms = [
    "latent" => :(kernel_latent(cluster, K; d = 2, name = "cross")),
    "dependent" => :(kernel_dep(unit = cluster, K = K, name = "cross")),
    "independent" => :(kernel_indep(cluster, K, "cross", false, 0.55)),
    "common" => :(kernel_indep(cluster, K; name = "cross", common = true)),
    "scalar" => :(kernel_scalar(cluster, K, name = "cross")),
    "unique" => :(kernel_unique(cluster, K, name = "cross")),
]

@testset "Pinned single-kernel Gaussian formulas" begin
    for (name, term) in terms
        fw = :(responses(a, b, c, d) ~ 1 + shared(x) + $term)
        fl = :(value ~ 0 + response + x + $term)
        wide_fit = gllvm(fw, wide; options...)
        long_fit = gllvm(fl, long; options..., response = :response)
        target = read_table(name * "-stats.csv")
        covariance = readdlm(joinpath(out, name * "-cov.csv"), ',', Float64; skipstart = 1)
        @test wide_fit.converged && long_fit.converged
        @test wide_fit.hessian_positive_definite && long_fit.hessian_positive_definite
        @test abs(wide_fit.loglik - only(target.loglik)) < 1e-6
        @test abs(wide_fit.loglik - long_fit.loglik) < 1e-8
        @test abs(wide_fit.sigma_eps - only(target.sigma)) < 2e-5
        @test maximum(abs, only(wide_fit.trait_covariances) - covariance) < 2e-5
        @test isapprox(only(wide_fit.trait_covariances), only(long_fit.trait_covariances); atol = 1e-6)
        @test last(wide_fit.beta) ≈ only(target.slope) atol = 2e-5 rtol = 0
        if name == "independent"
            effective = 0.55K + 0.45Diagonal(diag(K))
            @test only(wide_fit.sources).covariance ≈ effective atol = 1e-14
        end
        println(name, ": likelihood error ", abs(wide_fit.loglik - only(target.loglik)),
                ", trait covariance error ", maximum(abs, only(wide_fit.trait_covariances) - covariance))
    end
end

@testset "A bare wide predictor gives a slope per response" begin
    target = read_table("wide-specific-stats.csv")
    fit = gllvm(:(responses(a, b, c, d) ~ 1 + x +
                  kernel_indep(cluster, K, name = "cross", rho = 0.55)), wide; options...)
    @test fit.converged && fit.hessian_positive_definite
    @test length(fit.beta) == only(target.fixed_count) == 8
    @test abs(fit.loglik - only(target.loglik)) < 1e-6
    @test abs(fit.sigma_eps - only(target.sigma)) < 2e-5
    @test last(fit.coefficient_names, 4) == ["a:x", "b:x", "c:x", "d:x"]
end
