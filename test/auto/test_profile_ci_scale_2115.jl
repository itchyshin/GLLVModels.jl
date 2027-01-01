using GLLVModels, Test, Random, LinearAlgebra

# refs #2115: Gaussian `profile_ci` loading intervals were too narrow when `y` was
# in large units. Constrained refits stopped on a relative change of the NLL and
# on a raw gradient, both of which depend on the units of `y`. Distances from the
# estimate to each bound, in Wald SE units, must match across `y`, `1e-3 .* y`
# and `1e3 .* y`.
const _PROF2115_TERMS = ("Lambda_B[1,1]", "Lambda_B[5,1]", "Lambda_B[3,2]", "Lambda_B[8,2]")
const _PROF2115_SCALES = (1e-3, 1.0, 1e3)
const _PROF2115_SE_ATOL = 0.05

function _prof2115_issue_data()
    p, n, K = 8, 100, 2
    Random.seed!(11)
    L = tril(randn(p, K))
    for k in 1:K
        L[k, k] = abs(L[k, k]) + 0.5
    end
    Y = L * randn(K, n) .+ 0.7 .* randn(p, n)
    return Y, K
end

function _prof2115_se_distances(fit, y, term)
    i = GLLVModels._profile_parm_index(fit, term)
    se = GLLVModels._profile_wald_se(fit, i, y, nothing, nothing)
    e = fit.pars.θ_packed[i]
    ci = profile_ci(fit, i; y = y)
    return (lower = (e - ci.lower) / se, upper = (ci.upper - e) / se,
            method = ci.method, estimate = e, se = se, ci = ci)
end

@testset "profile_ci Gaussian loadings are invariant to the units of y (refs #2115)" begin
    Y, K = _prof2115_issue_data()
    baseline = Dict{String, NamedTuple}()

    f1 = fit_gaussian_gllvm(Y; K = K)
    @test f1.converged
    for term in _PROF2115_TERMS
        d = _prof2115_se_distances(f1, Y, term)
        @test d.method === :profile
        @test isfinite(d.lower) && isfinite(d.upper)
        @test d.lower > 1.5 && d.upper > 1.5
        baseline[term] = d
    end

    for s in _PROF2115_SCALES
        s == 1.0 && continue
        y = s .* Y
        fs = fit_gaussian_gllvm(y; K = K)
        @test fs.converged
        @testset "y × $s" begin
            for term in _PROF2115_TERMS
                d = _prof2115_se_distances(fs, y, term)
                b = baseline[term]
                @test d.method === :profile
                @test isfinite(d.lower) && isfinite(d.upper)
                @test isapprox(d.lower, b.lower; atol = _PROF2115_SE_ATOL)
                @test isapprox(d.upper, b.upper; atol = _PROF2115_SE_ATOL)
                @test isapprox(d.ci.lower / s, b.ci.lower; rtol = 5e-3)
                @test isapprox(d.ci.upper / s, b.ci.upper; rtol = 5e-3)
            end
        end
    end
end
