using GLLVModels, Test, Random, Distributions

# Q-F11-3 (G3): a bad dispersion / shape start is refused at entry with an ArgumentError that
# names the fitter and the argument. On main these gave loglik = -Inf with converged = false and
# no message, or a raw DomainError / MethodError / BoundsError.

@testset "dispersion start-value checks (Q-F11-3)" begin
    Random.seed!(11)
    p, n = 4, 30
    Ycnt = Float64.(rand(1:6, p, n))             # positive counts (also valid for NB, trunc NB, CMP)
    Ybeta = 0.05 .+ 0.9 .* rand(p, n)
    Ygam = 0.5 .+ rand(p, n)
    Ybin = Float64.(rand(0:3, p, n)); Nbin = fill(3, p, n)
    Ynorm = randn(p, n)

    bad(f, argsym, args...; kw...) = begin
        err = try
            f(args...; kw...); nothing
        catch e
            e
        end
        err isa ArgumentError && occursin(string(argsym), err.msg)
    end

    for v in (0.0, -1.0, NaN, Inf)
        @test bad(fit_nb_gllvm, :r_init, Ycnt; K = 1, r_init = v)
        @test bad(fit_nb1_gllvm, :φ_init, Ycnt; K = 1, φ_init = v)
        @test bad(fit_beta_gllvm, :φ_init, Ybeta; K = 1, φ_init = v)
        @test bad(fit_beta_gllvm_va, :φ_init, Ybeta; K = 1, φ_init = v)
        @test bad(fit_ordered_beta_gllvm, :φ_init, Ybeta; K = 1, φ_init = v)
        @test bad(fit_gamma_gllvm, :α_init, Ygam; K = 1, α_init = v)
        @test bad(fit_truncated_nbinom2_gllvm, :r_init, Ycnt; K = 1, r_init = v)
        @test bad(fit_truncated_nbinom2_gllvm_pertrait, :r_init, Ycnt; K = 1, r_init = v)
        @test bad(fit_compoisson_gllvm, :ν_init, Ycnt; K = 1, ν_init = v)
        @test bad(fit_tweedie_gllvm, :φ_init, Ygam; K = 1, φ_init = v)
        @test bad(fit_beta_binomial_gllvm, :φ_init, Ybin; K = 1, N = Nbin, φ_init = v)
        @test bad(fit_beta_binomial_gllvm_grouped, :φ_init, Ybin; K = 1, N = Nbin, φ_init = v)
        @test bad(fit_studentt_gllvm, :σ_init, Ynorm; K = 1, σ_init = v)
    end
    # a bad entry of a per-trait vector names the entry
    @test bad(fit_truncated_nbinom2_gllvm_pertrait, "r_init[2]", Ycnt; K = 1, r_init = [2.0, -1.0, 2.0, 2.0])

    # Tweedie power: strictly inside (1, 2)
    for v in (1.0, 2.0, 2.5, 0.5, NaN)
        @test bad(fit_tweedie_gllvm, :p_init, Ygam; K = 1, p_init = v)
    end
    # Student-t: nu_init > 1; vectors only with disp_group = :species and of length p
    for v in (1.0, 0.5, NaN, -2.0)
        @test bad(fit_studentt_gllvm, :nu_init, Ynorm; K = 1, nu_init = v)
    end
    @test bad(fit_studentt_gllvm, :σ_init, Ynorm; K = 1, σ_init = fill(1.0, p))                       # :shared
    @test bad(fit_studentt_gllvm, :nu_init, Ynorm; K = 1, nu_init = fill(4.0, p))                     # :shared
    @test bad(fit_studentt_gllvm, :σ_init, Ynorm; K = 1, σ_init = [1.0, 1.0], disp_group = :species) # length
    @test bad(fit_studentt_gllvm, :nu_init, Ynorm; K = 1, nu_init = [4.0, 4.0], disp_group = :species)
    @test bad(fit_studentt_gllvm, :σ_init, Ynorm; K = 1, σ_init = [1.0, -1.0, 1.0, 1.0], disp_group = :species)

    # valid starts still fit
    @test isfinite(fit_nb_gllvm(Ycnt; K = 1, r_init = 5.0).loglik)
    @test isfinite(fit_tweedie_gllvm(Ygam; K = 1, φ_init = 1.0, p_init = 1.4).loglik)
    @test isfinite(fit_studentt_gllvm(Ynorm; K = 1, σ_init = 1.0, nu_init = 4.0).loglik)
    @test isfinite(fit_studentt_gllvm(Ynorm; K = 1, σ_init = fill(1.0, p), nu_init = fill(4.0, p),
                                      disp_group = :species).loglik)
end
