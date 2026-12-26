# fam_categorical_latent — categorical response with one latent factor.
#
# Twin: gllvmTMB family=multinomial(), latent(0+trait|site, d=1, unique=FALSE),
# Laplace / ML. This is not miss_categorical (a categorical predictor with
# missing values; fit_mi_discrete_gllvm, draft #1681).
#
# Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Loadings are compared after
# one global sign alignment (the Laplace likelihood is invariant to λ -> -λ).

using GLLVModels, Test

const _FAM_CAT_DIR = joinpath(@__DIR__, "fixtures", "fam_categorical_latent")

function _fam_cat_within(a::Real, b::Real)
    return abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
end

function _fam_cat_estimates(path)
    out = Dict{String, Float64}()
    lines = readlines(path)
    for line in lines[2:end]
        isempty(strip(line)) && continue
        key, val = split(line, ',')
        out[strip(key, ['"', ' '])] = parse(Float64, strip(val, ['"', ' ']))
    end
    return out
end

function _fam_cat_data(path)
    lines = readlines(path)
    n = length(lines) - 1
    site = Vector{Int}(undef, n)
    y = Vector{Int}(undef, n)
    for (i, line) in enumerate(lines[2:end])
        a, b = split(line, ',')
        site[i] = parse(Int, strip(a))
        y[i] = parse(Int, strip(b))
    end
    return site, y
end

@testset "fam_categorical_latent" begin
    @testset "lambda = 0 is the fixed-effect softmax" begin
        y = [1, 2, 3, 2, 1, 3, 1, 2]
        β = [0.4, -0.2]
        ll = multinomial_latent_marginal_loglik(y, 1:length(y), β, [0.0, 0.0])
        ll_fe = GLLVModels.multinomial_loglik(reshape(y, 1, :), β)
        @test ll ≈ ll_fe atol = 1e-12
    end

    @testset "global sign flip leaves the Laplace likelihood unchanged" begin
        y = [1, 2, 2, 3, 1, 3, 2, 1, 3, 2]
        site = [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        β = [0.2, -0.4]
        λ = [0.7, -0.3]
        ll = multinomial_latent_marginal_loglik(y, site, β, λ)
        @test multinomial_latent_marginal_loglik(y, site, β, .-λ) ≈ ll atol = 1e-12
    end

    @testset "guards" begin
        y = [1, 2, 3, 1, 2, 3]
        site = [1, 1, 1, 2, 2, 2]
        @test_throws ArgumentError fit_multinomial_gllvm_latent(y; site = site, K = 2)
        @test_throws ArgumentError fit_multinomial_gllvm_latent(y; site = site, num_lv = 0)
        @test_throws ArgumentError fit_multinomial_gllvm_latent([1, 2, 1, 2]; site = [1, 1, 2, 2])
        @test_throws ArgumentError fit_multinomial_gllvm(y; K = 1)
        e = try
            fit_gllvm(reshape(y, 1, :); family = GLLVModels.Multinomial(), K = 1)
            nothing
        catch err
            err isa InterruptException && rethrow()
            err
        end
        @test e isa ArgumentError
        @test occursin("fixed-effects softmax only", e.msg)
    end

    @testset "one observation per site is refused" begin
        y = repeat([1, 2, 3], 10)
        e = try
            fit_multinomial_gllvm_latent(y; site = 1:30)
            nothing
        catch err
            err isa InterruptException && rethrow()
            err
        end
        @test e isa ArgumentError
        @test occursin("every site has one observation", e.msg)
        # A few single-observation sites among larger ones are fine.
        @test isfinite(fit_multinomial_gllvm_latent(y; site = [1:15; 1:13; 16; 17]).loglik)
    end

    @testset "large loadings: the site value is taken at the mode" begin
        # Laplace value at the mode found by bisection. The log-posterior slope is
        # strictly decreasing in u, so bisection cannot miss the mode.
        function by_bisection(counts, β, λ)
            l = [0.0; λ]
            η(u) = [0.0; β .+ λ .* u]
            p(u) = (v = exp.(η(u) .- maximum(η(u))); v ./ sum(v))
            slope(u) = -u + sum(counts .* l) - sum(counts) * sum(p(u) .* l)
            lo, hi = -60.0, 60.0
            for _ in 1:200
                mid = (lo + hi) / 2
                slope(mid) > 0 ? (lo = mid) : (hi = mid)
            end
            u = (lo + hi) / 2
            q = p(u)
            curv = 1 + sum(counts) * (sum(q .* l .^ 2) - sum(q .* l)^2)
            return sum(counts .* log.(q)) - u^2 / 2 - log(curv) / 2
        end
        # A full Newton step from u = 0 overshoots at each of these sites.
        for (β, λ, counts) in (([2.0, -2.0], [4.0, 3.0], [15, 0, 15]),
                               ([-3.0, -3.0], [4.0, -3.0], [10, 10, 0]),
                               ([-4.0, -1.0], [5.0, -2.0], [2, 26, 2]))
            y = reduce(vcat, fill(k, counts[k]) for k in 1:3)
            ll = multinomial_latent_marginal_loglik(y, ones(Int, length(y)), β, λ;
                                                    n_categories = 3)
            @test ll ≈ by_bisection(counts, β, λ) atol = 1e-8
        end
    end

    @testset "R Laplace fixture (seed 1206)" begin
        est = _fam_cat_estimates(joinpath(_FAM_CAT_DIR, "estimates.csv"))
        site, y = _fam_cat_data(joinpath(_FAM_CAT_DIR, "data.csv"))
        βr = [est["beta_cat2"], est["beta_cat3"]]
        λr = [est["lambda_cat2"], est["lambda_cat3"]]
        ll_at_r = multinomial_latent_marginal_loglik(y, site, βr, λr; n_categories = 3)
        @test _fam_cat_within(ll_at_r, est["loglik"])

        fit = fit_multinomial_gllvm_latent(y; site = site, n_categories = 3)
        @test fit.converged
        @test fit.marginal === :Laplace
        @test fit.n_categories == 3
        @test fit.n_sites == 80
        @test _fam_cat_within(fit.loglik, est["loglik"])
        @test _fam_cat_within(fit.β[1], βr[1])
        @test _fam_cat_within(fit.β[2], βr[2])
        s = sign(λr[1]) * sign(fit.λ[1])
        λj = s == 0 ? fit.λ : s .* fit.λ
        @test _fam_cat_within(λj[1], λr[1])
        @test _fam_cat_within(λj[2], λr[2])
    end
end
