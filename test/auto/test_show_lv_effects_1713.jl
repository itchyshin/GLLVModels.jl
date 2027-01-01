using GLLVModels, Test, Random, Distributions

# The rich display of a fit with latent-score predictors lists `extract_lv_effects(fit)`, one row
# per trait, beside the trait intercepts when the fit has them (refs #1713).
@testset "display: induced trait effects of X_lv" begin
    rng = MersenneTwister(1713)
    p, n = 4, 80
    x = randn(rng, n)
    X_lv = reshape(x, n, 1)
    η = 0.4 .+ [0.7, -0.5, 0.6, 0.4] * (0.6 .* x .+ randn(rng, n))'
    shown(fit) = sprint(show, MIME"text/plain"(), fit)
    lastrows(s) = split(s, "\n")[(end - p + 1):end]
    numbers(row) = parse.(Float64, split(row))

    Y = [rand(rng, Poisson(exp(e))) for e in η]
    fit = fit_poisson_gllvm(Y; K = 1, X_lv = X_lv)
    s = shown(fit)
    @test occursin("trait_intercept  X_lv[1]", s)
    got = reduce(vcat, permutedims.(numbers.(lastrows(s))))
    @test got ≈ hcat(fit.β, extract_lv_effects(fit)) atol = 1e-4

    # Ordinal fits have cut points, not trait intercepts.
    Yo = [1 + (e > -0.2) + (e > 0.9) for e in η .+ 0.5 .* randn(rng, p, n)]
    fito = fit_ordinal_gllvm(Yo; K = 1, X_lv = X_lv)
    so = shown(fito)
    @test occursin("X_lv[1]", so)
    @test !occursin("trait_intercept", so)
    goto = reduce(vcat, permutedims.(numbers.(lastrows(so))))
    @test goto ≈ extract_lv_effects(fito) atol = 1e-4

    # Without X_lv the display is as before.
    plain = shown(fit_poisson_gllvm(Y; K = 1))
    @test !occursin("X_lv", plain)
    @test !occursin("Induced trait effects", plain)
end
