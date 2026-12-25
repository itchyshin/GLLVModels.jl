# Issue #1237: a Gamma formula fit had one shared shape without covariates and one shape per
# trait with them. Both now have one shape per trait.
using GLLVModels, Test, Random, Distributions, StatsModels

@testset "Gamma formula without covariates: one shape per trait (#1237)" begin
    rng = MersenneTwister(1237); p, n = 4, 60
    x = randn(rng, n)
    a = [0.3, -0.2, 0.5, 0.1]; λ = [0.5, -0.4, 0.3, 0.6]; z = randn(rng, n)
    η = [a[t] + 0.4x[s] + λ[t] * z[s] for t in 1:p, s in 1:n]
    shape = [2.0, 4.0, 8.0, 3.0]
    Y = [rand(rng, Gamma(shape[t], exp(η[t, s]) / shape[t])) for t in 1:p, s in 1:n]
    data = (x = x,)

    f1 = gllvm(@formula(y ~ 1), Y, data; family = Gamma(), K = 1)
    @test length(f1.α) == p
    direct = GLLVModels.fit_gamma_gllvm_grouped(Y; K = 1)
    @test f1.loglik == direct.loglik
    @test GLLVModels.StatsAPI.dof(f1) == 3p
    fx = gllvm(@formula(y ~ 1 + x), Y, data; family = Gamma(), K = 1)
    @test length(fx.α) == p
    @test GLLVModels.StatsAPI.dof(fx) - GLLVModels.StatsAPI.dof(f1) == 1       # the slope only

    # The shared shape stays available, and `fit_gllvm` is unchanged.
    shared = gllvm(@formula(y ~ 1), Y, data; family = Gamma(), K = 1, disp_group = nothing)
    @test shared.loglik == fit_gamma_gllvm(Y; K = 1).loglik
    @test shared.α isa Real
    @test fit_gllvm(Y; family = Gamma(), K = 1).loglik == shared.loglik
    @test f1.loglik > shared.loglik                      # nested model

    # Routes that exist for a shared shape only keep working.
    @test gllvm(@formula(y ~ 1), Y, data; family = Gamma(), K = 1, row_eff = :fixed, iterations = 5) isa
          GLLVModels.RowEffectFit
    Xlv = reshape(x, n, 1)
    @test gllvm(@formula(y ~ 1), Y, data; family = Gamma(), K = 1, X_lv = Xlv, iterations = 5).alpha_lv !== nothing
    @test_throws r"disp_group = nothing" gllvm(@formula(y ~ 1), Y, data; family = Gamma(), K = 1, α_init = 2.0)
end
