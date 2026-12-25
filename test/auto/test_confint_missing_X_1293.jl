using Test, GLLVModels, Random

# A Gaussian fit made with a design `X` was given unusable intervals (NaN standard errors, or
# a profile that failed) when the interval call left `X` out. It is now asked for.
@testset "confint: refuses omitted X on Gaussian fits with a design (refs #1293)" begin
    rng = MersenneTwister(29)
    p, n, K = 4, 30, 1
    Y = randn(rng, p, n)
    X = ones(Float64, p, n, 1) .* reshape(collect(1.0:p), p, 1, 1)
    fit = fit_gaussian_gllvm(Y; K = K, X = X, g_tol = 1e-3)
    first_param = f -> (f isa AbstractVector ? f : f.pars.θ_packed)[1]
    @testset "$name" for (name, call) in (
            ("confint", (; kw...) -> confint(fit, Y; kw...)),
            ("vcov", (; kw...) -> vcov(fit, Y; kw...)),
            ("profile_ci", (; kw...) -> profile_ci(fit, 1; y = Y, kw...)),
            ("tmbprofile_wrapper", (; kw...) -> tmbprofile_wrapper(fit, 1; y = Y, kw...)),
            ("profile_ci_derived", (; kw...) ->
                GLLVModels.profile_ci_derived(fit, first_param; y = Y, kw...)))
        err = try
            call()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test startswith(err.msg, "$name requires the design matrix `X`")
        @test call(; X = X) !== nothing
    end
    ci = confint(fit, Y; X = X)
    @test ci.pd_hessian
    @test all(isfinite, ci.se)
end

@testset "confint: an all-held-at-zero fit needs no X (refs #1293)" begin
    rng = MersenneTwister(29)
    p, n, K = 4, 15, 1
    Y = randn(rng, p, n)
    X = ones(Float64, p, n, 1) .* reshape(collect(1.0:p), p, 1, 1)
    fit = fit_gaussian_gllvm(Y; K = K, X = X, β_fixed = [true], g_tol = 1e-3)
    ci = confint(fit, Y)
    @test ci.pd_hessian
    @test ci.se == confint(fit, Y; X = X).se
    @test profile_ci(fit, 1; y = Y).method === :profile
end

@testset "a fit that kept its data record still reuses the stored X (refs #1293)" begin
    rng = MersenneTwister(31)
    p, n = 4, 40
    X = reshape(repeat(randn(rng, 1, n), p, 1), p, n, 1)
    Y = 0.5 .* X[:, :, 1] .+ randn(rng, p, 1) * randn(rng, 1, n) .+ 0.6 .* randn(rng, p, n)
    M = trues(p, n); M[2, 3] = false
    fit = fit_gaussian_gllvm(Y; K = 1, X = X, mask = M)
    @test GLLVModels._has_gaussian_record(fit)
    @test isequal(confint(fit, Y).se, confint(fit, Y; X = X).se)
    @test isequal(profile_ci(fit, 1; y = Y), profile_ci(fit, 1; y = Y, X = X))
end
