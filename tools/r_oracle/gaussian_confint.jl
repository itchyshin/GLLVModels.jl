# Usage: julia --startup-file=no --project=ENV gaussian_confint.jl matched-gaussian.csv
using GLLVModels, Test

lines = readlines(only(ARGS))
@test first(lines) == "id,a,b,c"
Y = stack([parse.(Float64, split(line, ',')[2:4]) for line in lines[2:end]])
p, n = size(Y)
X = zeros(p, n, p)
for j in 1:p
    X[j, :, j] .= 1
end

@testset "Gaussian native interval methods and fit data" begin
    fit = fit_gaussian_gllvm(Y; K = 1, X)
    @test fit.converged
    @test fit.integration === nothing
    target = "beta[1]"
    @test_throws ArgumentError confint(fit; parm = target)
    @test_throws ArgumentError confint(fit; parm = target, method = :profile)
    @test_throws ArgumentError confint(fit, Y; X, parm = target, method = :unsupported)
    @test_throws ArgumentError confint(fit, Y; X, parm = target, method = "profile")
    native = confint(fit, Y; X, parm = target)
    wald = confint(fit, Y; X, parm = target, method = :wald)
    profile = confint(fit, Y; X, parm = target, method = :profile)
    @test native == wald
    @test profile.term == [target]
    @test all(isfinite, (only(profile.lower), only(profile.upper),
                         only(wald.lower), only(wald.upper)))
    @test maximum(abs, [profile.lower - wald.lower; profile.upper - wald.upper]) > 1e-6

    retained = fit_gaussian_gllvm(Y; K = 1, X, offset = zeros(p, n))
    @test retained.converged
    @test retained.integration.data.responses == Y
    @test retained.integration.data.design == X
    retained_profile = confint(retained; parm = target, method = :profile)
    @test retained_profile == confint(retained, Y; X, parm = target, method = :profile)
    # gllvmTMB 217a2e6b on this CSV. Replay gaussian_confint.R to refresh the oracle.
    r_profile = [0.5885878156187141, 1.169394133862504]
    r_wald = [0.5932035080637965, 1.164793262005705]
    @test isapprox(fit.logLik, -214.9776265364866; rtol = 0, atol = 1e-6)
    wide = gllvm(:(traits(a, b, c) ~ 1 + latent(1 | id, unique = false)),
                 (id = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :]); unit = :id)
    @test confint(wide; parm = "b_fix[1]") == wald
    r_ci = confint(wide; parm = "b_fix[1]", method = :profile, format = :matrix)
    @test r_ci.rownames == ["b_fix[1]"]
    @test r_ci.colnames == ("2.5 %", "97.5 %")
    @test isapprox(vec(Matrix(r_ci)), r_profile; rtol = 0, atol = 1e-4)
    r_ci_wald = confint(wide; parm = "b_fix[1]", method = :wald, format = :matrix)
    @test isapprox(vec(Matrix(r_ci_wald)), r_wald; rtol = 0, atol = 1e-4)
    println((likelihood = fit.logLik, wald, profile, retained_profile))
end
