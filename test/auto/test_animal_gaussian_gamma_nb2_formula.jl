using GLLVModels, DelimitedFiles, LinearAlgebra, Test

@testset "Gaussian–Gamma–NB2 automatic animal BIC" begin
    G = GLLVModels
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    table, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-gamma-nb2.csv"), ','; header=true)
    A = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2-kernel.csv"), ',', Float64)
    family = [G.Normal(), G.NegativeBinomial(2,.5), G.Gamma(3,1)]
    opts = (; family, kernel_env=(A=A,), kernel_labels=axes(A, 1))
    formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
                 latent(0 + trait | site, d="auto", unique=true))
    r_winner_ll = (-919.184653315245, -970.402105414157)
    r_winner_bic = (1929.806675066970, 2033.031235267080)
    complete = vec(all(x -> x isa Real && isfinite(x), table[:,3:end]; dims=2))
    for (i, input) in enumerate((table[complete,:], table))
        sites = Int.(input[:,1])
        Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), input[:,3:end]))
        @test count(!ismissing, Y) == (i == 1 ? 444 : 468)
        data = (; site=sites)
        sources = [
            SourceCovariance(A; groups=sites, name=:animal, mode=:indep),
            SourceCovariance(Matrix{Float64}(I, size(A)...); groups=sites, name=:tip, mode=:indep),
        ]
        auto = gllvm(formula, Y, data; opts..., return_selection=true)
        explicit = select_lv(Y, sources; family, site_groups=sites,
                             ranks=(animal=0:1, tip=0:1), criterion=:bic)
        row_stats(row) = (; row.ranks, row.status, row.loglik, row.nobs, row.npar, row.bic)
        @test auto.selection.complete && explicit.complete
        @test row_stats.(auto.selection.attempts) == row_stats.(explicit.attempts)
        @test auto.selection.best.ranks == explicit.best.ranks == (animal=0, tip=1)
        @test auto.fit.trait_covariances == explicit.best.fit.trait_covariances
        rows = auto.selection.attempts
        @test getproperty.(rows, :npar) == [12, 15, 15, 18]
        @test all(r -> r.nobs == count(!ismissing, Y), rows)
        # Nonwinning rows can converge to different local optima in R.
        @test auto.selection.best.loglik ≈ r_winner_ll[i] atol=1e-4 rtol=0
        @test auto.selection.best.bic ≈ r_winner_bic[i] atol=2e-4 rtol=0
        @test all(r -> r.status === :ok && r.fit.gradient_norm < 1e-5, rows)
        if i == 2
            @test auto.selection.observation_mask == explicit.observation_mask == .!ismissing.(Y)
        end

        for row in rows
            a, t = row.ranks
            numeric = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=$a, unique=true) +
                         latent(0 + trait | site, d=$t, unique=true))
            fitted = gllvm(numeric, Y, data; opts..., site_groups=sites)
            @test fitted.converged && row.fit.converged
            @test fitted.loglik ≈ row.loglik atol=1e-7 rtol=0
            @test all(maximum(abs, x-y) < 1e-5 for (x,y) in
                      zip(fitted.trait_covariances, row.fit.trait_covariances))
            @test fitted.gaussian_sd ≈ row.fit.gaussian_sd atol=1e-6 rtol=0
            @test fitted.sizes ≈ row.fit.sizes atol=1e-5 rtol=0
            @test fitted.shapes ≈ row.fit.shapes atol=1e-5 rtol=0
        end
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., criterion=:blocked_cv)
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., sigma_eps_fixed=.38)
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., mask=trues(size(Y)))
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., link=G.IdentityLink())
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., family=[G.Normal(), G.Gamma(3,1), G.Gamma(3,1)])
        @test_throws ArgumentError gllvm(formula, Y, data; opts..., site_groups=eachindex(sites))
        first_measurement = indexin(unique(sites), sites)
        @test_throws ArgumentError gllvm(formula, Y[:,Int.(first_measurement)], (; site=unique(sites)); opts...)
        no_gaussian_repeats = Matrix{Union{Missing,Float64}}(Y)
        no_gaussian_repeats[1, setdiff(axes(Y, 2), Int.(first_measurement))] .= missing
        @test_throws ArgumentError gllvm(formula, no_gaussian_repeats, data; opts...)
        @test_throws ArgumentError gllvm(
            :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=false) +
              latent(0 + trait | site, d="auto", unique=true)), Y, data; opts...)
        @test_throws ArgumentError gllvm(
            :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
              latent(0 + trait | site, d=1, unique=false)), Y, data; opts...)
    end
end
