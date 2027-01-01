using GLLVModels, Test, Random

# confint(fit, y; parm = [...]) dropped a group name the fit does not have (for example
# "sigma_B" on a fit without has_diag) when another entry matched, with no message.
@testset "confint: parm vector with a group the fit does not have" begin
    rng = MersenneTwister(1215)
    p, n = 4, 50
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)

    # the scalar form already refused
    @test_throws ArgumentError confint(fit, y; parm = "sigma_B")

    for m in (:wald, :bootstrap)
        e = try confint(fit, y; parm = ["sigma_eps", "sigma_B"], method = m, n_boot = 12) catch err; err end
        @test e isa ArgumentError
        @test occursin("sigma_B", e.msg)
        @test !occursin("\"sigma_eps\"", e.msg)
    end
    e = try confint(fit, y; parm = ["Lambda_W", "sigma_eps"]) catch err; err end
    @test e isa ArgumentError && occursin("Lambda_W", e.msg)

    # A group the fit does not have is refused even where the other entries gave rows,
    # and the message points to a call that runs: confint(fit, y).term.
    e = try confint(fit, y; parm = ["beta", "Lambda"]) catch err; err end
    @test e isa ArgumentError && occursin("\"beta\"", e.msg)
    @test occursin("confint(fit, y).term", e.msg)
    e = try confint(fit, y; parm = "nonsense") catch err; err end
    @test e isa ArgumentError && occursin("confint(fit, y).term", e.msg)
    @test confint(fit, y; parm = "Lambda").term == ["Lambda_B[$i,1]" for i in 1:p]
    @test "sigma_eps" in confint(fit, y).term

    # names the fit has are unchanged
    c = confint(fit, y; parm = ["sigma_eps", "Lambda_B"])
    @test c.term == vcat("sigma_eps", ["Lambda_B[$i,1]" for i in 1:p])
end
