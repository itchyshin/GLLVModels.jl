using GLLVModels, Test, Random

# bootstrap_ci(...; parms = :sigma_eps) was a TypeError from the keyword's type
# annotation; confint (`parm`) and profile_ci already accept a Symbol.
@testset "bootstrap_ci: parms accepts Symbol" begin
    rng = MersenneTwister(1215)
    p, n = 4, 50
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    kw = (y = y, n_boot = 12, seed = 7)

    ref = bootstrap_ci(fit; kw..., parms = "sigma_eps")
    @test ref.term == ["sigma_eps"]
    for sym in (:sigma_eps, [:sigma_eps], ["sigma_eps"])
        r = bootstrap_ci(fit; kw..., parms = sym)
        @test r.term == ref.term
        @test r.estimate == ref.estimate
        @test isequal(r.lower, ref.lower) && isequal(r.upper, ref.upper)
    end

    ref2 = bootstrap_ci(fit; kw..., parms = ["sigma_eps", "Lambda_B[2,1]"])
    mixed = bootstrap_ci(fit; kw..., parms = [:sigma_eps, "Lambda_B[2,1]"])
    @test mixed.term == ref2.term == ["sigma_eps", "Lambda_B[2,1]"]
    @test mixed.estimate == ref2.estimate
    @test isequal(mixed.lower, ref2.lower) && isequal(mixed.upper, ref2.upper)

    e = try bootstrap_ci(fit; kw..., parms = 1) catch err; err end
    @test e isa ArgumentError
    @test occursin("parms", e.msg)
    @test_throws ArgumentError bootstrap_ci(fit; kw..., parms = [1])
    @test_throws ArgumentError bootstrap_ci(fit; kw..., parms = 2.5)

    # What the docstring says about profile_ci: one name at a time, String or Symbol.
    a = profile_ci(fit, "sigma_eps"; y = y)
    b = profile_ci(fit, :sigma_eps; y = y)
    @test isequal(a, b)
    @test_throws MethodError profile_ci(fit, ["sigma_eps"]; y = y)
    @test_throws MethodError profile_ci(fit, [:sigma_eps]; y = y)
end
