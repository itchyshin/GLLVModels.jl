using GLLVModels, Test, Random, LinearAlgebra

@testset "slope_sd_ci validation and PD gate (f8-03)" begin
    G = GLLVModels
    rng = MersenneTwister(2); p = 5; L = 20; per = 10; n = L * per
    Λ = reshape([1.0, 0.8, 0.6, -0.5, 0.4], p, 1)
    grp = repeat(1:L, inner = per); Z = hcat(ones(n), randn(rng, n))
    b = randn(rng, L, 2) .* [0.8 0.5]
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+
        ones(p) * [dot(Z[i, :], b[grp[i], :]) for i in 1:n]'
    fs = fit_gaussian_random_slope(y, grp, Z; K = 1)
    mk(Λ, σ, Σ) = G.GaussianRandomSlopeFit(Λ, σ, Σ, fs.nlevels, fs.q, fs.loglik, true, fs.iterations)

    @testset "valid call" begin
        ci = G.slope_sd_ci(fs, y, grp, Z)
        @test length(ci) == 2
        for r in ci
            @test r.pd_hessian == true
            @test r.method === :transformed_wald
            @test isfinite(r.lower) && isfinite(r.upper)
            @test 0 < r.lower <= r.estimate <= r.upper
        end
    end

    @testset "inputs inconsistent with the fit throw" begin
        @test_throws ArgumentError G.slope_sd_ci(fs, y, grp[1:150], Z)
        @test_throws ArgumentError G.slope_sd_ci(fs, y, grp, vcat(Z, Z))
        @test_throws ArgumentError G.slope_sd_ci(fs, y, grp, Z[:, 1:1])
        @test_throws ArgumentError G.slope_sd_ci(fs, y[1:4, :], grp, Z)
        @test_throws ArgumentError G.slope_sd_ci(fs, y, min.(grp, L - 1), Z)
        err = try G.slope_sd_ci(fs, y, grp[1:150], Z) catch e; e end
        @test err isa ArgumentError && startswith(err.msg, "slope_sd_ci: ")
    end

    @testset "singular Σ_b returns failed rows" begin
        for Σ in ([1.0 1.0; 1.0 1.0], [0.5 0.0; 0.0 0.0])
            r = G.slope_sd_ci(mk(fs.Λ, fs.σ_eps, Σ), y, grp, Z)
            @test length(r) == 2
            for k in 1:2
                @test r[k].method === :failed
                @test r[k].pd_hessian == false
                @test isfinite(r[k].estimate)
                @test r[k].estimate ≈ sqrt(Σ[k, k])
                @test isnan(r[k].lower) && isnan(r[k].upper) && isnan(r[k].se_transformed)
                @test r[k].transform === :log
            end
        end
    end

    @testset "indefinite Hessian is reported non-PD" begin
        # Λ shrunk to ~0 is a saddle of the factor model: Hessian indefinite.
        fsad = mk(fs.Λ .* 1e-3, fs.σ_eps, fs.Σ_b)
        r = G.slope_sd_ci(fsad, y, grp, Z)
        for k in 1:2
            @test r[k].pd_hessian == false
            @test r[k].method === :failed
            @test isnan(r[k].lower) && isnan(r[k].upper)
        end
    end
end
