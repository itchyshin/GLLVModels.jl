using DelimitedFiles, GLLVModels, LinearAlgebra, Statistics, Test

length(ARGS) == 2 || error("Usage: known_scale_gaussian_dep.jl INPUT.csv ORACLE_DIR")
input, output = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
data = (id=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(data.id)
labels = ["a","b","c","d"]
long = map(reverse, (id=repeat(data.id,4), response=repeat(labels; inner=n),
                     value=vcat(data.a,data.b,data.c,data.d)))
expected(key) = readdlm(joinpath(output, "$key.tsv"), '\t', Float64)
wf = :(responses(a,b,c,d) ~ 1 + dep(1 | id))
lf = :(value ~ 0 + response + dep(0 + response | id))

@testset "Known observation SD Gaussian dep" begin
    Y = permutedims(raw[:,2:end])
    S = cov(Y; dims=2, corrected=false)
    for (key, sd) in (("05", .05), ("30", .30), ("65", .65))
        fits = (("wide", gllvm(wf, data; known_sigma_eps=sd)),
                ("long", gllvm(lf, long; response=:response, unit=:id, known_sigma_eps=sd)))
        for (layout, fit) in fits
            tag = "$key-$layout"
            @test fit.units == data.id
            @test fit.traits == labels
            @test coef(fit) ≈ vec(expected("$tag-coef")) atol=1e-6 rtol=0
            @test coef(fit) ≈ vec(mean(Y; dims=2)) atol=1e-14 rtol=0
            ll, df, obs, rdf, r_aic, r_bic = vec(expected("$tag-fit"))
            @test loglikelihood(fit; format=:report) ==
                  (; loglikelihood=loglikelihood(fit), df=14, nobs=4n)
            @test dof(fit) == df == 14
            @test nobs(fit) == obs == 4n
            @test dof_residual(fit) == rdf == 4n-14
            @test loglikelihood(fit) ≈ ll atol=1e-8 rtol=0
            @test aic(fit) ≈ r_aic atol=1e-8 rtol=0
            @test bic(fit) ≈ r_bic atol=1e-8 rtol=0
            @test deviance(fit) == -2loglikelihood(fit)
            fit_sigma = extract_Sigma(fit)
            @test isempty(fit_sigma.note)
            B = Matrix(fit_sigma.Sigma)
            @test fit_sigma.Sigma.rownames == labels
            @test fit_sigma.Sigma.colnames == Tuple(labels)
            sigma_gap = maximum(abs, B - expected("$tag-sigma"))
            @test sigma_gap < 1e-7
            @test B == Matrix(extract_Sigma(fit; part=:shared).Sigma)
            @test extract_Omega(fit) == B
            omega = extract_Omega(fit; rule=:gllvmtmb)
            @test maximum(abs, Matrix(omega.Omega) - expected("$tag-omega")) < 1e-7
            @test omega.R_Omega ≈ expected("$tag-omega-cor") atol=3e-7 rtol=0
            @test omega.tiers_used == ["B"] && isempty(omega.note)
            @test all(iszero, omega.residual_split.sigma2_total)
            without = extract_Omega(fit; rule=:gllvmtmb, link_residual=:none, tiers="unit")
            @test !hasproperty(without, :residual_split)
            @test without.Omega == omega.Omega

            @test all(iszero, extract_Sigma(fit; part=:unique).s)
            C = B + sd^2 * I
            ll_direct = -n/2 * (4log(2π) + logdet(Symmetric(C)) + tr(C \ S))
            @test loglikelihood(fit) ≈ ll_direct atol=1e-10 rtol=0
            @test (minimum(eigvals(Symmetric(B))) < 1e-10) == (sd == .65)
            @test fit_sigma.R ≈ expected("$tag-cor") atol=3e-7 rtol=0
            @test extract_correlations(fit) == fit_sigma.R
            table = extract_correlations(fit; format=:r_table)
            @test length(table) == 6
            for row in table
                @test row.correlation == fit_sigma.R[row.trait_i, row.trait_j]
                @test row.interval_status == "none"
            end
            shares = GLLVModels.VP(fit)
            @test shares.colnames == ("rr_B","residual")
            @test shares.rownames == labels
            @test shares[:, "residual"] ≈ sd^2 ./ diag(C) atol=1e-14 rtol=0
            @test Matrix(shares) ≈ expected("$tag-vp") atol=1e-7 rtol=0
            @info "Known-scale dep gaps" tag covariance=sigma_gap likelihood=abs(ll-loglikelihood(fit))
        end
    end
    baseline = gllvm(wf, data; known_sigma_eps=.3)
    large = (id=data.id, a=1e80 .* data.a, b=1e80 .* data.b,
             c=1e80 .* data.c, d=1e80 .* data.d)
    scaled = gllvm(wf, large; known_sigma_eps=3e79)
    @test isfinite(loglikelihood(scaled))
    @test extract_correlations(scaled) ≈ extract_correlations(baseline) atol=1e-13 rtol=0
    @test Matrix(GLLVModels.VP(scaled)) ≈ Matrix(GLLVModels.VP(baseline)) atol=1e-13 rtol=0

    all_floor = gllvm(wf, data; known_sigma_eps=10.0)
    @test isfinite(loglikelihood(all_floor))
    @test all(iszero, extract_Sigma(all_floor).Sigma)
    @test all(isnan, extract_correlations(all_floor))
    @test GLLVModels.VP(all_floor)[:, "residual"] == ones(4)
    # This variance is representable, but the rounded Gram matrix is rank one.
    small = 2.0^-30
    x = [-1.0,-1.0,1.0,1.0]
    z = [-1.0,1.0,-1.0,1.0]
    near = (id=1:4, a=x, b=x .+ small .* z)
    near_fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | id)), near; known_sigma_eps=2.0^-38)
    large_eigen = (2 + small^2 + hypot(2, small^2)) / 2
    small_eigen = small^2 / large_eigen
    exact = -2 * (2log(2π) + log(large_eigen) + log(small_eigen) + 2)
    @test loglikelihood(near_fit) ≈ exact atol=1e-5 rtol=0

    # A thin factorization omits null directions when responses outnumber rows.
    undersampled = map(values -> values[1:2], data)
    short_fit = gllvm(wf, undersampled; known_sigma_eps=.3)
    S_short = cov(Y[:,1:2]; dims=2, corrected=false)
    C_short = Matrix(extract_Sigma(short_fit).Sigma) + .3^2 * I
    exact_short = -(4log(2π) + logdet(Symmetric(C_short)) + tr(C_short \ S_short))
    @test loglikelihood(short_fit) ≈ exact_short atol=1e-12 rtol=0

    tiny_sd = 2.0^-60
    short_tiny = gllvm(wf, undersampled; known_sigma_eps=tiny_sd)
    single_direction = sum(abs2, (Y[:,1] .- Y[:,2]) ./ 2)
    exact_tiny = -(4log(2π) + log(single_direction) + 3log(tiny_sd^2) + 1)
    @test loglikelihood(short_tiny) ≈ exact_tiny atol=1e-12 rtol=0
    @test_throws ArgumentError extract_latent_scores(baseline)
    @test_throws ArgumentError confint(baseline)

    for sd in (nothing, missing, true, 0.0, -1.0, Inf, NaN, 1e200, 1e-200, [0.3])
        @test_throws ArgumentError gllvm(wf, data; known_sigma_eps=sd)
    end
    @test_throws ArgumentError gllvm(wf, data)
    @test_throws ArgumentError gllvm(wf, data; known_sigma_eps=.3, weights=ones(n))
    @test_throws ArgumentError gllvm(wf, data; known_sigma_eps=.3, unit=:unknown)
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + dep(1 | id, common=true)),
                                      data; known_sigma_eps=.3)
    @test_throws ArgumentError gllvm(lf, map(col -> col[2:end], long); known_sigma_eps=.3)
    @test_throws ArgumentError gllvm(lf, map(col -> vcat(col, col[1]), long); known_sigma_eps=.3)
    legacy = gllvm(:(traits(a,b,c,d) ~ dep(1 | id)), data; known_sigma_eps=.3)
    @test loglikelihood(legacy) == loglikelihood(gllvm(wf, data; known_sigma_eps=.3))
end
