using GLLVModels, Test, Random

# The `*_laplace_grad` entry points loop over the columns of `Y` and take
# `view(mask, :, s)` / `view(N, :, s)` under `@inbounds`. A `mask` or `N` with
# fewer columns than `Y` was read out of bounds and gave a finite but wrong
# gradient (a BoundsError only under --check-bounds=yes), and a `β` longer than
# `size(Λ, 1)` shifted the packed `[β; pack_lambda(Λ)]` layout and returned a
# gradient of the wrong length. They now raise an ArgumentError.
@testset "Laplace gradients reject mis-sized inputs" begin
    Random.seed!(20261214)
    p, n, K = 5, 7, 2
    Λ = GLLVModels.unpack_lambda(0.5 .* randn(GLLVModels.rr_theta_len(p, K)), p, K)
    β = 0.3 .* randn(p)
    Yc = rand(0:6, p, n)                          # counts
    Ypos = exp.(0.5 .* randn(p, n))               # positive continuous
    Yprop = clamp.(rand(p, n), 0.05, 0.95)        # proportions
    N = fill(8, p, n)
    Yb = rand(0:8, p, n)
    good = trues(p, n)

    grads = (
        poisson  = (; kw...) -> GLLVModels.poisson_laplace_grad(Yc, Λ, β; kw...),
        nb       = (; kw...) -> GLLVModels.nb_laplace_grad(Yc, Λ, β, 2.5; kw...),
        gamma    = (; kw...) -> GLLVModels.gamma_laplace_grad(Ypos, Λ, β, 3.0; kw...),
        beta     = (; kw...) -> GLLVModels.beta_laplace_grad(Yprop, Λ, β, 4.0; kw...),
        binomial = (; kw...) -> GLLVModels.binomial_laplace_grad(Yb, N, Λ, β; kw...),
    )

    @testset "$(name): mask" for name in keys(grads)
        g = grads[name]
        if name === :poisson
            # A correctly sized all-true mask is still the unmasked gradient.
            @test g(; mask = good) ≈ g() rtol = 1e-10
            @test all(isfinite, g())
        end
        @test_throws ArgumentError g(; mask = trues(p, n - 2))
        @test_throws ArgumentError g(; mask = trues(p, n + 2))
        @test_throws ArgumentError g(; mask = trues(p - 1, n))
    end

    @testset "binomial: trial matrix N" begin
        @test_throws ArgumentError GLLVModels.binomial_laplace_grad(Yb, fill(8, p, n - 2), Λ, β)
        @test_throws ArgumentError GLLVModels.binomial_laplace_grad(Yb, fill(8, p - 1, n), Λ, β)
        @test_throws ArgumentError GLLVModels.binomial_laplace_grad(Yb, fill(8, p, n + 2), Λ, β)
    end

    @testset "β and Y against size(Λ, 1)" begin
        βlong = vcat(β, 1.0)
        @test_throws ArgumentError GLLVModels.poisson_laplace_grad(Yc, Λ, βlong)
        @test_throws ArgumentError GLLVModels.nb_laplace_grad(Yc, Λ, βlong, 2.5)
        @test_throws ArgumentError GLLVModels.gamma_laplace_grad(Ypos, Λ, βlong, 3.0)
        @test_throws ArgumentError GLLVModels.beta_laplace_grad(Yprop, Λ, βlong, 4.0)
        @test_throws ArgumentError GLLVModels.binomial_laplace_grad(Yb, N, Λ, βlong)
        @test_throws ArgumentError GLLVModels.poisson_laplace_grad(Yc[1:3, :], Λ, β)
        @test_throws ArgumentError GLLVModels.poisson_laplace_grad(Yc, Λ, β[1:3])
    end
end
