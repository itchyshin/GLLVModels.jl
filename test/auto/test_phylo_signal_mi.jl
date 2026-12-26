using GLLVModels, Test, LinearAlgebra, Random, Statistics, ForwardDiff
using DelimitedFiles

# phylo_signal_mi and the residual (nugget) covariate model of
# fit_gaussian_mi_phylo (refs #1649, scorecard row miss_miss_control).
# gllvmTMB's phylogenetic covariate model is x = α + sd_x g_x + e with
# g_x ~ N(0, A) and e ~ N(0, σ_mi² I); fit_gaussian_mi_phylo(...; nugget = true)
# fits the same model. The fixture in test/fixtures/phylo_signal_mi/ was made by
# gen_phylo_signal_mi.R (gllvmTMB 0.9.2, R 4.6.0).

const _PSMI_DIR = joinpath(@__DIR__, "..", "fixtures", "phylo_signal_mi")

function _psmi_fixture()
    Y = readdlm(joinpath(_PSMI_DIR, "Y.csv"), ',', Float64; skipstart = 1)
    xs = readdlm(joinpath(_PSMI_DIR, "x.csv"), ','; skipstart = 1)[:, 1]
    x = Union{Missing, Float64}[v == "NA" ? missing : Float64(v) for v in xs]
    A = readdlm(joinpath(_PSMI_DIR, "A.csv"), ',', Float64; skipstart = 1)
    ref = readdlm(joinpath(_PSMI_DIR, "r_reference.csv"), ','; skipstart = 1)
    r = Dict(String(strip(string(ref[i, 1]), '"')) => Float64(ref[i, 2]) for i in axes(ref, 1))
    return Y, x, A, r
end

@testset "phylo_signal_mi and the nugget covariate model" begin
    Y, x, A, r = _psmi_fixture()
    fit = fit_gaussian_mi_phylo(Y, x, A; K = 1, nugget = true)

    @testset "gllvmTMB parity (30 species, 40 sites, 5 missing species)" begin
        @test fit.converged
        @test fit.nugget
        @test fit.n_missing == 5
        # Gaussian marginal is exact on both sides, so the optima coincide.
        @test fit.logLik ≈ r["logLik"] atol = 1e-6
        @test fit.sd_x ≈ r["sd_x"] rtol = 1e-5
        @test fit.sigma_mi ≈ r["sigma_x"] rtol = 1e-5
        @test fit.σ_eps ≈ r["sigma_eps"] rtol = 1e-5
        # α is weakly identified (it only moves the 5 missing species' means);
        # gllvmTMB stopped with max |gradient| ≈ 4e-3, so compare it loosely.
        @test fit.α ≈ r["alpha"] rtol = 1e-2
        @test fit.σ_x == fit.sd_x
        ps = phylo_signal_mi(fit)
        @test keys(ps) == (:variable, :lambda, :sd_x, :sigma_x, :weak, :threshold)
        @test ps.variable == "x"
        @test ps.lambda ≈ r["lambda"] rtol = 1e-6
        @test ps.sd_x ≈ r["sd_x"] rtol = 1e-5
        @test ps.sigma_x ≈ r["sigma_x"] rtol = 1e-5
        @test ps.weak == (r["weak"] == 1.0)
        @test ps.threshold == r["threshold"]
        @test ps.lambda ≈ ps.sd_x^2 / (ps.sd_x^2 + ps.sigma_x^2)
        @test phylo_signal_mi(fit; threshold = 0.95).weak
        @test phylo_signal_mi(fit; variable = "x").lambda == ps.lambda
    end

    @testset "argument handling and messages" begin
        @test_throws ArgumentError phylo_signal_mi((a = 1,))
        @test_throws ArgumentError phylo_signal_mi(42)
        err = try phylo_signal_mi(fit; variable = "z"); nothing catch e; e end
        @test err isa ArgumentError && occursin("Unknown modelled missing predictor", err.msg)
        named = fit_gaussian_mi_phylo(Y, x, A; K = 1, nugget = true, variable = "body_mass",
                                      iterations = 5)
        @test phylo_signal_mi(named).variable == "body_mass"
        # A non-phylogenetic missing-predictor fit (fit_gaussian_mi_fiml shape).
        nonphy = (b_x = 1.0, μ_x = 0.0, σ_x = 1.0, eblup_x = [0.0, 1.0])
        err = try phylo_signal_mi(nonphy); nothing catch e; e end
        @test err isa ArgumentError && occursin("does not have a phylogenetic covariate model", err.msg)
    end

    @testset "default nugget = false is unchanged and refused by phylo_signal_mi" begin
        decay(p, d) = [exp(-d * abs(i - j)) for i in 1:p, j in 1:p]
        p, n = 6, 60
        Ad = decay(p, 0.4)
        Random.seed!(11)
        xd = 0.3 .+ 0.7 .* (cholesky(Symmetric(Ad)).L * randn(p))
        Λ = [0.7, 0.5, -0.4, 0.3, 0.2, -0.3]
        yd = 0.5 .+ 0.8 .* xd .+ Λ * randn(1, n) .+ 0.3 .* randn(p, n)
        xm = Vector{Union{Missing, Float64}}(xd); xm[[2, 5]] .= missing
        old = fit_gaussian_mi_phylo(yd, xm, Ad; K = 1)
        @test keys(old) == (:b_x, :a, :α, :σ_x, :σ_eps, :Λ, :eblup_x, :logLik, :converged,
                            :n_missing)
        err = try phylo_signal_mi(old); nothing catch e; e end
        @test err isa ArgumentError && occursin("nugget = true", err.msg)
        new = fit_gaussian_mi_phylo(yd, xm, Ad; K = 1, nugget = true)
        @test new.converged
        # The nugget model nests the one-variance model.
        @test new.logLik ≥ old.logLik - 1e-6
    end

    @testset "nugget NLL: σ_mi → 0 limit and AD-clean" begin
        decay(p, d) = [exp(-d * abs(i - j)) for i in 1:p, j in 1:p]
        p, n, K = 6, 40, 1
        Ad = decay(p, 0.4)
        Random.seed!(2)
        y = randn(p, n)
        obs = [1, 2, 4, 6]; mis = [3, 5]
        xo = [0.1, -0.4, 0.8, 0.3]
        Λ = [0.6, 0.5, -0.4, 0.3, 0.2, -0.3]
        θold = vcat(0.2, 0.8, 0.3, log(0.7), log(0.3), Λ)
        pc = GLLVModels._mi_phylo_precompute(Ad, obs, mis)
        f_old = GLLVModels._mi_phylo_nll(θold, y, xo, obs, mis, pc, p, n, K)
        f_lim = GLLVModels._mi_phylo_nugget_nll(vcat(θold, log(1e-7)), y, xo, obs, mis, Ad, p, n, K)
        @test f_lim ≈ f_old rtol = 1e-9
        f(θ) = GLLVModels._mi_phylo_nugget_nll(θ, y, xo, obs, mis, Ad, p, n, K)
        θ = vcat(θold, log(0.4))
        g_ad = ForwardDiff.gradient(f, θ)
        h = 1e-6
        g_fd = map(eachindex(θ)) do i
            θp = copy(θ); θm = copy(θ); θp[i] += h; θm[i] -= h
            (f(θp) - f(θm)) / (2h)
        end
        @test maximum(abs, g_ad .- g_fd) < 1e-6
    end

    @testset "lambda edge cases and the weak-signal warning" begin
        weakfit = (α = 0.0, eblup_x = [0.0], sd_x = 0.02, sigma_mi = 1.0, variable = "x")
        ps = phylo_signal_mi(weakfit)
        @test ps.weak
        @test ps.lambda < 0.2
        @test_logs (:warn, r"weak") phylo_signal_mi(weakfit; warn = true)
        @test_logs phylo_signal_mi(weakfit)
        @test_logs phylo_signal_mi(fit; warn = true)   # strong signal: no warning
        zero = (α = 0.0, eblup_x = [0.0], sd_x = 0.0, sigma_mi = 0.0)
        pz = phylo_signal_mi(zero)
        @test isnan(pz.lambda)
        @test !pz.weak
    end
end
