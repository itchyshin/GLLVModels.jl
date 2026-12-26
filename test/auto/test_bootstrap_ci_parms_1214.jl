using GLLVModels, Test, Random

# bootstrap_ci(...; parms = [...]) dropped a name that matched no term when another
# entry matched, with no message, and resolved `parms` only after all n_boot refits.
@testset "bootstrap_ci: unknown parms names" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)

    # refits are counted through the internal seam, to show the refusal comes first
    calls = Ref(0)
    counting(yb; kw...) = (calls[] += 1; fit_gaussian_gllvm(yb; kw...))

    e = try
        bootstrap_ci(fit; y = y, n_boot = 12, parms = ["sigma_eps", "sigma_esp"], _refit = counting)
    catch err
        err
    end
    @test e isa ArgumentError
    @test occursin("sigma_esp", e.msg)
    @test !occursin("\"sigma_eps\"", e.msg)
    @test calls[] == 0

    @test_throws ArgumentError bootstrap_ci(fit; y = y, n_boot = 12, parms = "bogus", _refit = counting)
    @test_throws ArgumentError bootstrap_ci(fit; y = y, n_boot = 12, parms = ["Lambda_B[9,1]"], _refit = counting)
    @test_throws ArgumentError bootstrap_ci(fit; y = y, n_boot = 12, parms = String[], _refit = counting)
    e = try bootstrap_ci(fit; y = y, n_boot = 12, parms = [1], _refit = counting) catch err; err end
    @test e isa ArgumentError
    @test calls[] == 0

    # valid selections are unchanged, in the order asked for
    all_ = bootstrap_ci(fit; y = y, n_boot = 12, seed = 3)
    sub = bootstrap_ci(fit; y = y, n_boot = 12, seed = 3, parms = ["Lambda_B[2,1]", "sigma_eps"])
    @test sub.term == ["Lambda_B[2,1]", "sigma_eps"]
    i = [findfirst(==(t), all_.term) for t in sub.term]
    @test sub.estimate == all_.estimate[i]
    @test isequal(sub.lower, all_.lower[i]) && isequal(sub.upper, all_.upper[i])
    @test bootstrap_ci(fit; y = y, n_boot = 12, seed = 3, parms = "sigma_eps").term == ["sigma_eps"]
end
