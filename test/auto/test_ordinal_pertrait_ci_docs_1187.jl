# Native confint on per-trait ordinal fits (#1187 doc parity).

using GLLVModels, Random, Test

@testset "per-trait ordinal native confint (#1187)" begin
    Random.seed!(81)
    p, K, n, C = 4, 1, 120, 4
    β = 0.2 .* randn(p)
    Λ = 0.55 .* ones(p, K)
    τ_row = [0.0, 0.8, 1.7]
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n
        η = β .+ Λ * randn(K)
        for t in 1:p
            u = rand()
            cum = 0.0
            cat = C
            for c in 1:C
                Fhi = c == C ? 1.0 : inv(1 + exp(-(τ_row[c] - η[t])))
                Flo = c == 1 ? 0.0 : inv(1 + exp(-(τ_row[c - 1] - η[t])))
                cum += Fhi - Flo
                if u <= cum
                    cat = c
                    break
                end
            end
            Y[t, s] = cat
        end
    end
    fit = fit_ordinal_gllvm_pertrait(Y; K = K, iterations = 80)
    @test fit.converged
    ci = confint(fit, Y; method = :wald)
    @test all(isfinite, ci.lower)
    @test all(isfinite, ci.upper)
    @test "tau[1,2]" in ci.term
end

# The pages that say what is available must not deny intervals that the code has.
@testset "docs do not deny grouped Tweedie or per-trait ordinal intervals (#1187)" begin
    root = joinpath(@__DIR__, "..", "..")
    for page in ("README.md", "docs/src/gllvmtmb-parity.md", "docs/src/roadmap.md",
                 "docs/src/confidence-intervals.md")
        txt = replace(read(joinpath(root, page), String), r"\s+" => " ")
        @test !occursin(r"(grouped Tweedie|per-trait ordinal)[^.;|]{0,80}status-gated"i, txt)
        @test !occursin(r"grouped Tweedie[^.;|]{0,80}(unavailable|follow-up)"i, txt)
        @test !occursin(r"per-trait ordinal[- ]cutpoint CI endpoints are follow-ups"i, txt)
    end
    Random.seed!(1187)
    p, n = 4, 80
    z = randn(n)
    mu = exp.(0.3 .+ [0.6, 0.4, -0.5, 0.3] .* z')
    Y = [mu[t, s] * rand() * 2 * (rand() < 0.85) for t in 1:p, s in 1:n]
    fit = fit_tweedie_gllvm_grouped(Y; K = 1, group = [1, 1, 2, 2], power = 1.5)
    ci = confint(fit, Y; method = :wald)
    @test all(in(ci.term), ("beta[1]", "phi[1]", "phi[2]"))
    i = findfirst(==("beta[1]"), ci.term)
    @test ci.lower[i] < ci.estimate[i] < ci.upper[i]
end
