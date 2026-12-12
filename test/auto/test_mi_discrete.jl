using Test, GLLVModels, DelimitedFiles, Distributions, Random

# Fake "ordered factor" type: parent module defines `isordered`, as CategoricalArrays does.
module FakeOrderedCat
struct OrdVec <: AbstractVector{Union{Missing,String}}
    v::Vector{Union{Missing,String}}
end
Base.size(x::OrdVec) = size(x.v)
Base.getindex(x::OrdVec, i::Int) = x.v[i]
isordered(::OrdVec) = true
end

const _MID_DIR = joinpath(@__DIR__, "..", "fixtures", "parity_mi_discrete")

function _mid_load(case)
    raw, hdr = readdlm(joinpath(_MID_DIR, case * "_data.csv"), ','; header = true)
    col(n) = raw[:, findfirst(==(n), vec(hdr))]
    Y = Matrix{Float64}(hcat(col("t1"), col("t2"))')
    xs = [string(v) for v in col("x")]
    x = Union{Missing,String}[v == "" ? missing : v for v in xs]
    z = Float64.(col("z")); w = Float64.(col("w"))
    return Y, x, z, w
end
function _mid_ref(case)
    raw, _ = readdlm(joinpath(_MID_DIR, case * "_fit.csv"), ','; header = true)
    return Dict(String(r[1]) => Float64(r[2]) for r in eachrow(raw))
end

# Independent brute-force marginal log-likelihood (plain loops, Distributions.logpdf).
function _mid_brute(Y, x, z, Xx, lev, predictor, a, B, γ, σ, βx, cuts)
    T, n = size(Y); K = length(lev); tot = 0.0
    for u in 1:n
        lp = zeros(K)
        if predictor === :categorical
            e = [0.0; [sum(Xx[u, j] * βx[j, k-1] for j in axes(Xx, 2)) for k in 2:K]]
            lp .= e .- log(sum(exp.(e)))
        else
            ηx = sum(Xx[u, j] * βx[j] for j in axes(Xx, 2); init = 0.0)
            F(v) = 1 / (1 + exp(-v))
            cdf_ = [F(c - ηx) for c in cuts]
            pr = [cdf_[1]; [cdf_[k] - cdf_[k-1] for k in 2:K-1]; 1 - cdf_[K-1]]
            lp .= log.(pr)
        end
        resp(k) = sum(logpdf(Normal(a[t] + B[t, 1] * z[u] + (k > 1 ? γ[k-1] : 0.0), σ), Y[t, u]) for t in 1:T)
        if ismissing(x[u])
            terms = [lp[k] + resp(k) for k in 1:K]
            tot += log(sum(exp.(terms)))
        else
            k = findfirst(==(x[u]), lev)
            tot += lp[k] + resp(k)
        end
    end
    return tot
end

@testset "missing discrete predictor (mi_discrete)" begin
    for (case, pred, lev) in (("categorical", :categorical, ["forest", "grass", "wetland"]),
                              ("ordered", :cumulative_logit, ["low", "medium", "high"]))
        Y, x, z, w = _mid_load(case)
        Z = reshape(z, :, 1)
        Xx = pred === :categorical ? hcat(ones(length(z)), z, w) : hcat(z, w)
        ref = _mid_ref(case)

        @testset "$case: brute force == fit loglik; invariants" begin
            fit = fit_mi_discrete_gllvm(Y, x, Z, Xx; predictor = pred, levels = lev)
            @test fit.converged
            @test fit.missing_units == [5, 14, 27, 41, 53]
            @test all(abs.(sum(fit.state_probs, dims = 2) .- 1) .< 1e-10)
            bf = _mid_brute(Y, x, z, Xx, lev, pred, fit.intercepts, fit.slopes, fit.gamma,
                            fit.sigma, fit.beta_x, fit.cutpoints)
            @test fit.loglik ≈ bf rtol = 1e-9
            # fixed (non-optimal) parameters: the internal marginal equals the brute force
            rng = MersenneTwister(3)
            a = randn(rng, 2); B = randn(rng, 2, 1); γ = randn(rng, 2); σ = 0.7
            βx = pred === :categorical ? randn(rng, 3, 2) : randn(rng, 2)
            cuts = [-0.4, 0.9]
            xi = [ismissing(v) ? 0 : findfirst(==(v), lev) for v in x]
            ll = sum(GLLVModels._mi_discrete_unit_ll(Y, trues(size(Y)), xi, Z, Xx, 3, pred, a, B, γ, σ,
                                                     pred === :categorical ? vec(βx) : βx, cuts))
            @test ll ≈ _mid_brute(Y, x, z, Xx, lev, pred, a, B, γ, σ, βx, cuts) rtol = 1e-10

            # relabel the levels: softmax likelihood is invariant to the baseline
            fit2 = fit_mi_discrete_gllvm(Y, x, Z, Xx; predictor = pred, levels = reverse(lev))
            if pred === :categorical   # softmax baseline invariance
                @test fit2.loglik ≈ fit.loglik rtol = 1e-6
                @test fit2.state_probs[:, [3, 2, 1]] ≈ fit.state_probs atol = 1e-4
            end
        end

        @testset "$case: parity vs gllvmTMB c6a2bce" begin
            fit = fit_mi_discrete_gllvm(Y, x, Z, Xx; predictor = pred, levels = lev, traits = ["t1", "t2"])
            @test fit.loglik ≈ ref["ll"] rtol = 1e-6
            @test fit.coefficients["b.t1"] ≈ ref["b.t1"] atol = 1e-4
            @test fit.coefficients["b.t2"] ≈ ref["b.t2"] atol = 1e-4
            @test fit.coefficients["g.t1:z1"] ≈ ref["g.t1"] atol = 1e-4
            @test fit.coefficients["g.t2:z1"] ≈ ref["g.t2"] atol = 1e-4
            @test fit.gamma[1] ≈ ref["x.2"] atol = 1e-4
            @test fit.gamma[2] ≈ ref["x.3"] atol = 1e-4
            @test fit.sigma ≈ ref["sigma"] atol = 1e-4
            if pred === :categorical
                for k in 2:3, j in 1:3
                    @test fit.beta_x[j, k-1] ≈ ref["beta_x.$k.$j"] atol = 1e-4
                end
            else
                @test fit.beta_x ≈ [ref["beta_x.1"], ref["beta_x.2"]] atol = 1e-4
                @test fit.cutpoints ≈ [ref["cutpoint.1"], ref["cutpoint.2"]] atol = 1e-4
            end
        end
    end

    @testset "refusals" begin
        Y, x, z, w = _mid_load("categorical")
        Z = reshape(z, :, 1); Xx = hcat(ones(length(z)), z, w)
        lev = ["forest", "grass", "wetland"]
        # K < 3
        x2 = Union{Missing,String}[ismissing(v) ? missing : (v == "wetland" ? "grass" : v) for v in x]
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x2, Z, Xx)
        # ordered data given to the unordered model
        xo = FakeOrderedCat.OrdVec(x)
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, xo, Z, Xx; predictor = :categorical)
        # a declared category absent from the observed values
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; levels = [lev; "swamp"])
        # latent requested, unsupported family, unknown predictor, observed value outside levels
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; latent = 1)
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; family = Poisson())
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; predictor = :probit)
        @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; levels = ["forest", "grass", "x"])
    end
end

@testset "mi_discrete: argument-shape refusals and edge inputs" begin
    Y, x, z, w = _mid_load("categorical")
    n = length(z)
    Z = reshape(z, :, 1); Xx = hcat(ones(n), z, w)
    # wrong lengths / row counts
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x[1:end-1], Z, Xx)
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z[1:end-1, :], Xx)
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx[1:end-1, :])
    # covariates must be fully observed
    Zn = copy(Z); Zn[3, 1] = NaN
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Zn, Xx)
    Xn = copy(Xx); Xn[3, 2] = NaN
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xn)
    # no observed x at all
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, Union{Missing,String}[missing for _ in 1:n], Z, Xx)
    # traits of the wrong length
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; traits = ["only_one"])
    # the ordered-factor refusal applies to :categorical only
    xo = FakeOrderedCat.OrdVec(x)
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, xo, Z, Xx; predictor = :categorical)

    # no missing cells: the fit runs and returns empty missing_units / state_probs
    xfull = copy(x)
    for u in findall(ismissing, x)
        xfull[u] = "forest"
    end
    fit = fit_mi_discrete_gllvm(Y, xfull, Z, Xx; levels = ["forest", "grass", "wetland"])
    @test fit.converged
    @test isempty(fit.missing_units)
    @test size(fit.state_probs) == (0, 3)
    @test isfinite(fit.loglik)
end

@testset "mi_discrete: cumulative-logit tail log-probabilities stay exact" begin
    # A difference of logistic cdfs rounds to 0 in the tails; the log-probabilities must keep
    # following the exact values (BigFloat reference) and keep a non-zero gradient.
    cuts = [-0.4, 0.9]
    function exact(η, k)
        setprecision(BigFloat, 4096) do
            F(v) = 1 / (1 + exp(-big(v)))
            lo = k == 1 ? big(0.0) : F(cuts[k-1] - η)
            up = k == 3 ? big(1.0) : F(cuts[k] - η)
            Float64(log(up - lo))
        end
    end
    lp(η) = vec(GLLVModels._mi_discrete_logprior(:cumulative_logit, reshape([η], 1, 1), 3, [1.0], cuts))
    for η in (0.0, 2.5, -2.5, 30.0, -30.0, 40.0, -40.0, 800.0, -800.0)
        got = lp(η)
        for k in 1:3
            @test got[k] ≈ exact(η, k) rtol = 1e-12 atol = 1e-15
        end
        η < 700 && @test sum(exp.(got)) ≈ 1 rtol = 1e-12
    end
    # d/dη log Pr(x = 3) -> 1 and d/dη log Pr(x = 1) -> -1 in the far tails (was 0)
    d(η, k) = (GLLVModels._mi_discrete_logprior(:cumulative_logit, reshape([η + 1e-3], 1, 1), 3, [1.0], cuts)[1, k] -
               GLLVModels._mi_discrete_logprior(:cumulative_logit, reshape([η - 1e-3], 1, 1), 3, [1.0], cuts)[1, k]) / 2e-3
    @test d(-40.0, 3) ≈ 1 atol = 1e-8
    @test d(-40.0, 2) ≈ 1 atol = 1e-8
    @test d(40.0, 1) ≈ -1 atol = 1e-8
    @test d(40.0, 2) ≈ -1 atol = 1e-8
end

@testset "mi_discrete: fully missing trait refused; tuple trait names accepted" begin
    Y, x, z, w = _mid_load("categorical")
    n = length(z)
    Z = reshape(z, :, 1); Xx = hcat(ones(n), z, w)
    lev = ["forest", "grass", "wetland"]
    # a trait with no observed cell has an unidentified intercept and slope: refuse, name it
    Yn = copy(Y); Yn[2, :] .= NaN
    @test_throws ArgumentError fit_mi_discrete_gllvm(Yn, x, Z, Xx; levels = lev)
    err = try
        fit_mi_discrete_gllvm(Yn, x, Z, Xx; levels = lev, traits = ("len", "mass"))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("mass", err.msg)
    # a partly missing trait still fits
    Yp = copy(Y); Yp[2, 1:10] .= NaN
    @test fit_mi_discrete_gllvm(Yp, x, Z, Xx; levels = lev).converged
    # tuple names (strings or symbols) give the same fit as a vector
    ref = fit_mi_discrete_gllvm(Y, x, Z, Xx; levels = lev, traits = ["len", "mass"])
    for tr in (("len", "mass"), (:len, :mass))
        fit = fit_mi_discrete_gllvm(Y, x, Z, Xx; levels = lev, traits = tr)
        @test fit.traits == ["len", "mass"]
        @test fit.loglik == ref.loglik
        @test fit.coefficients == ref.coefficients
    end
    @test_throws ArgumentError fit_mi_discrete_gllvm(Y, x, Z, Xx; traits = ("only_one",))
end
