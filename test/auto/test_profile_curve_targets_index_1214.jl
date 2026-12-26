using GLLVModels, Test, Random

# profile_curve_targets indexed the term list with a caller integer directly:
# 0 or an index past the last term raised BoundsError, after the curves of the
# earlier targets had already been run.
@testset "profile_curve_targets: target validation" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    N = length(fit.pars.θ_packed)

    for bad in (0, N + 1, -1)
        e = try profile_curve_targets(fit, [bad]; y = y) catch err; err end
        @test e isa ArgumentError
        @test occursin("out of range 1:$N", e.msg)
    end
    # a bad target after a good one is refused too
    @test_throws ArgumentError profile_curve_targets(fit, [1, N + 1]; y = y)
    # neither an index nor a name
    e = try profile_curve_targets(fit, [1.0]; y = y) catch err; err end
    @test e isa ArgumentError
    @test occursin("integer index or a term name", e.msg)

    # an unknown name after a good target is refused before any curve is run: without `y`
    # the first curve would throw its own error
    for bad in (["sigma_eps", "nope"], [:sigma_eps, :nope], Any[1, "nope"])
        for kw in ((y = y,), NamedTuple())
            e = try profile_curve_targets(fit, bad; kw...) catch err; err end
            @test e isa ArgumentError
            @test occursin("Could not resolve parm selector \"nope\"", e.msg)
        end
    end

    # valid targets are unchanged
    d = profile_curve_targets(fit, Any[1, "Lambda_B[2,1]", :sigma_eps]; y = y)
    @test Set(keys(d)) == Set(["sigma_eps", "Lambda_B[2,1]"])
    @test d["sigma_eps"].method === :profile
    @test length(profile_curve_targets(fit; y = y)) == N
end
