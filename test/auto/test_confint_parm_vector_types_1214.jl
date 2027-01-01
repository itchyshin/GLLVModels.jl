using GLLVModels, Test, Random

# confint(fit, y; parm = [1, 2]) reached String(::Int) and raised MethodError.
@testset "confint: parm vector entries must be names" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)

    for (bad, m) in (([1, 2], :wald), ([1], :profile), (Any["sigma_eps", 2], :wald), ([1.5], :bootstrap))
        e = try confint(fit, y; parm = bad, method = m, n_boot = 12) catch err; err end
        @test e isa ArgumentError
        @test occursin("term names", e.msg)
    end

    # names and symbols are unchanged
    c = confint(fit, y; parm = ["sigma_eps", :Lambda_B])
    @test c.term == vcat("sigma_eps", ["Lambda_B[$i,1]" for i in 1:p])
    @test all(isfinite, c.lower) && all(isfinite, c.upper)
end
