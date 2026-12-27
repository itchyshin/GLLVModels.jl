using GLLVModels, Test, Random

# Ordinal fitters infer the category count C from the largest observed code, so a replicate (or
# a data set) in which a rare top category did not occur is fitted with fewer cutpoints. The
# bootstrap adapters then dropped such replicates (`fb.C == C || return nothing`): with 4
# traits, a top category in about 5% of cells and 60 sites, `confint(...; method = :bootstrap,
# n_boot = 40)` kept 31 of 40 on main. The keyword `C` fixes the count; the bootstrap refit
# passes the fit's own `C`.

function _ord_ncat_data_1215(; p = 4, n = 60, seed = 11)
    rng = MersenneTwister(seed)
    λ = [0.9, -0.7, 0.6, 0.8]
    z = randn(rng, n)
    Y = zeros(Int, p, n)
    for t in 1:p, s in 1:n
        u = rand(rng)
        η = λ[t] * z[s] + log(u / (1 - u))        # logit-link latent variable
        # cutpoints give a top category (4) in about 5% of cells
        Y[t, s] = η < -1.5 ? 1 : η < 0.5 ? 2 : η < 3.0 ? 3 : 4
    end
    return Y
end

@testset "ordinal category-count keyword C (Q-F24-5)" begin
    Y = _ord_ncat_data_1215()
    kw = (; K = 1, g_tol = 1e-6, iterations = 1000)

    @testset "(a) C equal to the inferred count gives the identical fit" begin
        f0 = fit_ordinal_gllvm_pertrait(Y; kw...)
        f1 = fit_ordinal_gllvm_pertrait(Y; C = f0.C, kw...)
        f2 = fit_ordinal_gllvm_pertrait(Y; C = maximum(f0.C), kw...)
        @test f1.loglik == f0.loglik && f1.Λ == f0.Λ && f1.τ == f0.τ && f1.β == f0.β
        @test f1.C == f0.C
        @test f2.C == f0.C || all(f2.C .>= f0.C)
        s0 = fit_ordinal_gllvm(Y; kw...)
        s1 = fit_ordinal_gllvm(Y; C = s0.C, kw...)
        @test s1.loglik == s0.loglik && s1.Λ == s0.Λ && s1.τ == s0.τ && s1.C == s0.C
        X = reshape(randn(MersenneTwister(3), 4, 60), 4, 60, 1)
        c0 = fit_ordinal_gllvm_pertrait_cov(Y; X = X, kw...)
        c1 = fit_ordinal_gllvm_pertrait_cov(Y; X = X, C = c0.C, kw...)
        @test c1.loglik == c0.loglik && c1.Λ == c0.Λ && c1.τ == c0.τ && c1.C == c0.C
    end

    @testset "(b) an absent top category, C one larger, runs and returns C as given" begin
        Yb = copy(Y)
        Yb[2, Yb[2, :] .== 4] .= 3            # trait 2 loses its top category
        f0 = fit_ordinal_gllvm_pertrait(Yb; kw...)
        Cbig = copy(f0.C); Cbig[2] += 1
        f = fit_ordinal_gllvm_pertrait(Yb; C = Cbig, kw...)
        @test f.C == Cbig
        @test size(f.τ, 2) == maximum(Cbig) - 1
        @test isfinite(f.loglik)
        println("  (b) per-trait fit with an unobserved top category: converged = ", f.converged)
        fi = fit_ordinal_gllvm_pertrait(Yb; C = maximum(Cbig), kw...)   # integer broadcast to all traits
        @test fi.C == fill(maximum(Cbig), 4)
        s = fit_ordinal_gllvm(Yb .* 0 .+ clamp.(Yb, 1, 3); C = 4, kw...)
        @test s.C == 4 && length(s.τ) == 3
        X = reshape(randn(MersenneTwister(3), 4, 60), 4, 60, 1)
        c = fit_ordinal_gllvm_pertrait_cov(Yb; X = X, C = Cbig, kw...)
        @test c.C == Cbig
    end

    @testset "(c) C below the observed maximum, or malformed, throws" begin
        @test_throws ArgumentError fit_ordinal_gllvm(Y; C = 3, kw...)
        @test_throws ArgumentError fit_ordinal_gllvm_pertrait(Y; C = 3, kw...)
        @test_throws ArgumentError fit_ordinal_gllvm_pertrait(Y; C = [4, 4, 3, 4], kw...)
        @test_throws DimensionMismatch fit_ordinal_gllvm_pertrait(Y; C = [4, 4], kw...)
        X = reshape(randn(MersenneTwister(3), 4, 60), 4, 60, 1)
        @test_throws ArgumentError fit_ordinal_gllvm_pertrait_cov(Y; X = X, C = 2, kw...)
        err = try fit_ordinal_gllvm_pertrait(Y; C = [4, 4, 3, 4], kw...) catch e; e end
        @test occursin("C[3]", sprint(showerror, err))
    end

    @testset "(d) bootstrap keeps every replicate whose only defect is a missing category" begin
        fit = fit_ordinal_gllvm_pertrait(Y; kw...)
        @test fit.C == fill(4, 4)
        n_boot = 20
        ci = confint(fit, Y; method = :bootstrap, n_boot = n_boot, seed = 5)
        # what main kept: refit each replicate with the count inferred from it, and drop the
        # replicate when that count differs from the fit's (the old `fb.C == C` guard)
        ad = GLLVModels._family_ci(fit, Y)
        n_lack = 0; n_main = 0
        for b in 1:n_boot
            Yb = ad.simulate(MersenneTwister(5 + b))
            fb = fit_ordinal_gllvm_pertrait(Yb; kw...)
            if fb.C == fit.C
                n_main += fb.converged
            else
                n_lack += 1
            end
        end
        println("  (d) replicates lacking a category: ", n_lack, " of ", n_boot,
                "; kept on main: ", n_main, "; kept with C passed: ", ci.n_converged)
        @test n_lack > 0                       # the case is exercised
        @test ci.n_converged > n_main          # lacking replicates are refitted, not dropped
        @test ci.n_converged <= n_boot
    end
end
