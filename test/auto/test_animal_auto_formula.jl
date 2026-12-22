using GLLVModels, DelimitedFiles, LinearAlgebra, Test

@testset "Automatic Gaussian animal rank formula" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    animal_fixture(name) = joinpath(assets, "animal-fixed-a-$name")
    Y = permutedims(readdlm(animal_fixture("Y-sites.csv"), ',', Float64))
    A = readdlm(animal_fixture("A-ordered.csv"), ',', Float64)
    labels = readlines(animal_fixture("labels.txt"))
    sigma = .38
    groups = eachindex(labels)
    data = (; site=labels)
    options = (; kernel_env=(A=A,), kernel_labels=labels, sigma_eps_fixed=sigma)
    formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
                 latent(0 + trait | site, d="auto", unique=true))
    sources = [
        SourceCovariance(A; groups, name=:animal, rank=1, unique=true),
        SourceCovariance(Matrix{Float64}(I, size(A)...); groups, name=:tip, rank=1, unique=true),
    ]
    identity_link = GLLVModels.IdentityLink()
    result = gllvm(formula, Y, data; options..., link=identity_link, return_selection=true)
    explicit = select_lv(Y, sources; ranks=(animal=0:1, tip=0:1), criterion=:bic,
                         sigma_eps_fixed=sigma)
    score(r) = (; r.ranks, r.status, r.loglik, r.nobs, r.npar, r.bic)
    @test result.selection.complete && explicit.complete
    @test score.(result.selection.attempts) == score.(explicit.attempts)
    @test result.selection.best.ranks == explicit.best.ranks == (animal=0, tip=0)
    @test result.fit.trait_covariances == explicit.best.fit.trait_covariances
    @test result.fit.parameters == explicit.best.fit.parameters
    r_animal = Diagonal([.165476526436458, .379720864597483, .588281952736930, .531490243722752])
    r_tip = Diagonal([.892131234665940, .495557604415017, .303296008948217, .659851164326247])
    @test maximum(abs, result.fit.trait_covariances[1] - r_animal) < 5e-4
    @test maximum(abs, result.fit.trait_covariances[2] - r_tip) < 5e-4

    # Candidate likelihoods and measured-cell BIC from the matched R fixture.
    r_ll = [-205.080864035293, -197.171088401125, -199.228888140612, -193.422417039281]
    r_bic = [469.799487665498, 473.859189595466, 477.974789074439, 486.241100070082]
    attempts = result.selection.attempts
    @test Tuple.(getproperty.(attempts, :ranks)) == [(0,0), (0,1), (1,0), (1,1)]
    @test all(r -> r.status === :ok && r.nobs == 144, attempts)
    @test getproperty.(attempts, :npar) == [12, 16, 16, 20]
    @test getproperty.(attempts, :loglik) ≈ r_ll atol=1e-4 rtol=0
    @test getproperty.(attempts, :bic) ≈ r_bic atol=2e-4 rtol=0

    for attempt in attempts
        animal, tip = attempt.ranks
        numeric_formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=$animal, unique=true) +
                            latent(0 + trait | site, d=$tip, unique=true))
        numeric = gllvm(numeric_formula, Y, data; options..., link=identity_link)
        @test numeric.loglik == attempt.loglik
        @test numeric.trait_covariances == attempt.fit.trait_covariances
    end

    fixed_formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=1, unique=true) +
                       latent(0 + trait | site, d=1, unique=true))
    fixed = gllvm(fixed_formula, Y, data; options..., link=identity_link, return_selection=true)
    @test fixed.selection.complete
    @test fixed.fit.loglik == explicit.attempts[4].loglik
    @test fixed.fit.trait_covariances == explicit.attempts[4].fit.trait_covariances
    @test_throws ArgumentError("quoted Gaussian formulas require an identity link") gllvm(
        fixed_formula, Y, data; options..., link=GLLVModels.LogLink())

    failed = gllvm(formula, Y, data; options..., link=identity_link, iterations=0,
                   return_selection=true)
    @test length(failed.selection.attempts) == 4
    @test all(row -> row.status === :nonconverged, failed.selection.attempts)
    @test !failed.selection.complete && failed.selection.best === nothing && failed.fit === nothing

    one_formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
                     latent(0 + trait | site, d=1, unique=true))
    one = gllvm(one_formula, Y, data; options..., ranks=(0:1, 1), return_selection=true)
    one_ref = select_lv(Y, sources; ranks=(animal=0:1,), criterion=:bic,
                        sigma_eps_fixed=sigma)
    @test score.(one.selection.attempts) == score.(one_ref.attempts)
    @test one.selection.best.ranks == (animal=0,)
    @test one.fit.trait_covariances == explicit.attempts[2].fit.trait_covariances
    tip_formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=1, unique=true) +
                     latent(0 + trait | site, d="auto", unique=true))
    tip_auto = gllvm(tip_formula, Y, data; options..., ranks=(1, 0:1), return_selection=true)
    tip_ref = select_lv(Y, sources; ranks=(tip=0:1,), criterion=:bic,
                        sigma_eps_fixed=sigma)
    @test score.(tip_auto.selection.attempts) == score.(tip_ref.attempts)
    @test tip_auto.selection.best.ranks == (tip=0,)
    @test tip_auto.fit.trait_covariances == explicit.attempts[3].fit.trait_covariances

    # A numeric zero holds the diagonal source in place. Only the other
    # source appears in the candidate key, even when its chosen rank is zero.
    held_zero = (
        (:(y ~ 1 + animal_latent(0 + trait | site, A=A, d=0, unique=true) +
                  latent(0 + trait | site, d="auto", unique=true)), :tip, (0, 0:1), [1, 2]),
        (:(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
                  latent(0 + trait | site, d=0, unique=true)), :animal, (0:1, 0), [1, 3]),
    )
    for (fixed_zero_formula, searched, ranks, indices) in held_zero
        selected = gllvm(fixed_zero_formula, Y, data; options..., ranks, return_selection=true)
        @test selected.selection.complete
        @test [r.ranks for r in selected.selection.attempts] ==
              [NamedTuple{(searched,)}((d,)) for d in 0:1]
        @test [r.loglik for r in selected.selection.attempts] ==
              [r.loglik for r in explicit.attempts[indices]]
        @test selected.fit.trait_covariances == explicit.best.fit.trait_covariances
        @test all(>(0), diag(selected.fit.trait_covariances[searched === :tip ? 1 : 2]))
    end

    reversed = reverse(groups)
    explicit_scale = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto",
                                             unique=true, rho=1) +
                        latent(0 + trait | site, d=1, unique=true))
    reindexed = gllvm(explicit_scale, Y, data;
                      kernel_env=(A=A[reversed, reversed],), kernel_labels=labels[reversed],
                      sigma_eps_fixed=sigma, ranks=(0:1, 1), return_selection=true,
                      link=GLLVModels.IdentityLink())
    @test score.(reindexed.selection.attempts) == score.(one.selection.attempts)

    @test_throws ArgumentError gllvm(formula, Y, data;
                                     kernel_env=(A=A,), kernel_labels=labels)
    @test_throws ArgumentError gllvm(formula, Y, data; options..., sigma_eps_fixed=0)
    @test_throws ArgumentError gllvm(formula, Y, data; options..., criterion=:blocked_cv)
    @test_throws ArgumentError gllvm(formula, Y, data; options..., criterion=:aic)
    @test_throws ArgumentError gllvm(formula, Y, data; options..., family=GLLVModels.Poisson())
    @test_throws ArgumentError gllvm(formula, Y, data; options..., mask=trues(size(Y)))
    @test_throws ArgumentError gllvm(formula, Y, data; options..., link=GLLVModels.LogLink())
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", rho=.5) +
          latent(0 + trait | site, d=0)), Y, data; options...)
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=1, rho=1) +
          latent(0 + trait | site, d=0)), Y, data; options...)
    @test_throws ArgumentError gllvm(formula, Y, (; site=fill(first(labels), length(labels))); options...)
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + animal_latent(site, A=A, d="auto") + latent(site)), Y, data; options...)
    @test_throws ArgumentError gllvm(formula, Y, data; options..., ranks=(0:1, 0:1), max_candidates=3)
    @test_throws ArgumentError gllvm(one_formula, Y, data; options..., ranks=(animal=0:1, tip=[0]))
    @test_throws ArgumentError gllvm(formula, Y, data; options..., kernel_labels=vcat("other", labels[2:end]))
    for invalid_labels in [vcat(labels[2], labels[2:end]),
                           vcat(missing, labels[2:end]), vcat(NaN, labels[2:end])]
        @test_throws ArgumentError("kernel_labels must be distinct and nonmissing") gllvm(
            formula, Y, data; options..., kernel_labels=invalid_labels)
    end

    identity_A = Matrix{Float64}(I, size(A)...)
    near_identity(delta) = (1 - delta) * identity_A + delta * ones(size(A))
    alias_error = ArgumentError(
        "automatic animal rank selection requires distinct animal and ordinary group covariance")
    for aliased in (identity_A, 2 * identity_A, near_identity(1e-11))
        @test_throws alias_error gllvm(formula, Y, data; options..., kernel_env=(A=aliased,))
    end
    # This example is deliberately near the boundary. Exercise the same
    # covariance guard as the formula without requiring the fit to qualify.
    distinct = SourceCovariance(near_identity(1e-10); groups, name=:animal)
    ordinary = SourceCovariance(identity_A; groups, name=:tip, mode=:indep)
    @test isnothing(GLLVModels._check_animal_rank_covariance(distinct, ordinary))
    singular = ones(size(A))
    @test_throws ArgumentError gllvm(formula, Y, data; options..., kernel_env=(A=singular,))
    incomplete = Matrix{Union{Float64,Missing}}(Y)
    incomplete[1] = missing
    @test_throws ArgumentError gllvm(formula, incomplete, data; options...)
end
