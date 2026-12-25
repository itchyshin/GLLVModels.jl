using GLLVModels, Test, Random, Distributions

# fit_roweffect_gllvm (fit_gllvm(...; row_eff = :fixed)) gives every site its own row effect.
# A site with no observed cell has nothing to estimate that parameter from. The fit used to
# return converged = true, count the unidentified row effect in dof (AIC 2 too high per empty
# site), and, when the empty site was the reference site (column 1), return intercepts shifted
# by an arbitrary constant. It is now refused, like a trait with no observed cell.
@testset "row effects: a site with no observed cell is refused" begin
    rng = MersenneTwister(1214)
    p, n, K = 5, 40, 1
    β = 0.5 .+ 0.3 .* randn(rng, p); Λ = 0.5 .* randn(rng, p); ρ = 0.4 .* randn(rng, n)
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(β[t] + ρ[s] + Λ[t] * z[s]))) for t in 1:p, s in 1:n]

    @testset "empty reference site (column 1)" begin
        m = trues(p, n); m[:, 1] .= false
        err = try
            fit_gllvm(Y; family = Poisson(), K = K, row_eff = :fixed, mask = m); nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("site 1", msg)
        @test occursin("no observed cell", msg)
        @test occursin("row effect", msg)
    end

    @testset "empty sites elsewhere, mask and missing" begin
        m = trues(p, n); m[:, [7, 20]] .= false
        @test_throws ArgumentError fit_gllvm(Y; family = Poisson(), K = K, row_eff = :fixed, mask = m)
        @test_throws ArgumentError fit_roweffect_gllvm(Y; family = Poisson(), K = K, mask = m)
        msg = try
            fit_roweffect_gllvm(Y; family = Poisson(), K = K, mask = m); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("site 7", msg)
        @test occursin("7, 20", msg)
        Ym = Matrix{Union{Missing, Int}}(Y); Ym[:, 7] .= missing
        @test_throws ArgumentError fit_gllvm(Ym; family = Poisson(), K = K, row_eff = :fixed)
        # other families on the same route
        Yb = Int.(Y .> 1)
        @test_throws ArgumentError fit_gllvm(Yb; family = Binomial(), K = K, row_eff = :fixed, mask = m)
        @test_throws ArgumentError fit_gllvm(Y; family = NegativeBinomial(), K = K, row_eff = :fixed, mask = m)
    end

    @testset "a partly observed site is still fitted, and dropping the empty site is the fit" begin
        m = trues(p, n); m[1:(p - 1), 7] .= false; m[2, 12] = false   # site 7 keeps one cell
        f = fit_gllvm(Y; family = Poisson(), K = K, row_eff = :fixed, mask = m)
        @test f isa RowEffectFit
        @test isfinite(f.loglik)
        @test length(f.ρ) == n
        @test dof(f) == p + (n - 1) + p
        # no mask and an all-true mask are untouched
        f0 = fit_gllvm(Y; family = Poisson(), K = K, row_eff = :fixed)
        f1 = fit_gllvm(Y; family = Poisson(), K = K, row_eff = :fixed, mask = trues(p, n))
        @test f0.loglik == f1.loglik
        @test f0.ρ == f1.ρ
    end
end
