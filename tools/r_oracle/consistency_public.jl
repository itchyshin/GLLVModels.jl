using DelimitedFiles, GLLVModels, LinearAlgebra, Random, Test
using Distributions: Normal, Poisson

dir = only(ARGS)
formula = :(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false))
loadcase(name) = readdlm(joinpath(dir,"$name-data.tsv"), '\t', Float64; header=true)[1]
data_table(rows) = (unit=Int.(rows[:,1]), a=rows[:,2], b=rows[:,3], c=rows[:,4])
long_formula = @formula(value ~ 1)
function long_consistency_data()
    raw, _ = readdlm(joinpath(dir, "gaussian_long-data.tsv"), '\t', Any; header=true)
    return (; unit=Int.(raw[:,1]), response=String.(raw[:,2]), value=Float64.(raw[:,3]))
end
const REFUSAL = "The consistency check cannot run: simulation not available for this template."

@testset "Ordinary consistency checks match the pinned refusal" begin
    for (name,family) in (("gaussian",Normal()), ("gaussian_long",Normal()),
                          ("gaussian_no_se",Normal()), ("poisson",Poisson()))
        fit = if name == "gaussian_long"
            gllvm(long_formula, long_consistency_data(); unit=:unit, response=:response, K=1, keep_data=true)
        else
            gllvm(formula, data_table(loadcase(name)); unit=:unit, family)
        end
        reference_ll = parse(Float64,readchomp(joinpath(dir,"$name-ll.txt")))
        @test loglikelihood(fit) ≈ reference_ll atol=2e-6 rtol=0
        refusals = readdlm(joinpath(dir,"$name-refusals.tsv"),'\t',Any;header=true)[1]
        @test size(refusals,1) == 4
        for (n_sim, estimate, error_class) in eachrow(refusals)
            @test error_class == "gllvmTMB_check_consistency_simulation_unavailable"
            result = try
                gllvmTMB_check_consistency(fit; rule="gllvmtmb", n_sim=Int(n_sim),
                                            seed=420, estimate=estimate=="TRUE")
            catch error
                error
            end
            @test result isa ArgumentError && startswith(result.msg,REFUSAL)
        end
        @test_throws ArgumentError(REFUSAL *
            " Use gllvmTMB_diagnose to check convergence and the fitted gradient.") gllvmTMB_check_consistency(fit; rule=:gllvmtmb)
    end
end

@testset "Native Gaussian diagnostic preserves the fitted intercepts" begin
    data = data_table(loadcase("gaussian"))
    fit = gllvm(formula,data; unit=:unit)
    native = gllvmTMB_check_consistency(fit; n_sim=12, seed=420)
    @test isequal(native,gllvmTMB_check_consistency(fit; rule="native",n_sim=12,seed=420))
    @test size(native.scores) == (12,7)
    @test all(isfinite,native.scores)
    @test native.threshold == 2
    @test native.joint_p_value === missing
    @test native.marginal_p_value ≈ 0.7589940570336299 atol=2e-5
    @test_throws ArgumentError gllvmTMB_check_consistency(fit; n_sim=1)
    @test_throws ArgumentError gllvmTMB_check_consistency(fit; estimate=true)
    @test_throws ArgumentError gllvmTMB_check_consistency(fit; rule=missing)
    @test_throws ArgumentError gllvmTMB_check_consistency(fit.fit,fit.responses; X=fit.design)

    # Check the first score against an independent Gaussian covariance likelihood.
    # The packed vector gives three means, log residual SD, and three rank-one loadings.
    params = fit.fit.pars.θ_packed
    p,n = size(fit.responses)
    rng = MersenneTwister(420)
    simulation = fit.fit.pars.Λ * randn(rng,1,n) +
                 fit.fit.pars.σ_eps .* randn(rng,p,n) .+
                 fit.fit.pars.β
    function marginal_nll(theta)
        L = GLLVModels.unpack_lambda(view(theta,5:7), p,1)
        factor = cholesky(Symmetric(L*L' + exp(2theta[4])*I))
        U = simulation .- view(theta,1:3)
        return (n*logdet(factor) + dot(U,factor\U))/2
    end
    for k in eachindex(params)
        plus, minus = copy(params), copy(params)
        plus[k] += 1e-5
        minus[k] -= 1e-5
        numerical = (marginal_nll(plus) - marginal_nll(minus)) / 2e-5
        @test native.scores[1,k] ≈ numerical atol=1e-6
    end
end

@testset "Ordinary Gaussian score-consistency display" begin
    pinned(name) = read(joinpath(dir, "display-$name.txt"), String)
    fit = gllvm(formula, data_table(loadcase("gaussian")); unit=:unit)
    args = (; n_sim=12, seed=420)
    native = gllvmTMB_check_consistency(fit; args...)
    text = gllvmTMB_check_consistency(fit; args..., format=:text)
    long_fit = gllvm(long_formula, long_consistency_data(); unit=:unit, response=:response, K=1, keep_data=true)
    long_report = gllvmTMB_check_consistency(long_fit; args...)
    long_text = gllvmTMB_check_consistency(long_fit; args..., format=:text)
    @test long_report.scores ≈ native.scores atol=1e-5 rtol=0
    @test long_text == text
    no_data = gllvm(long_formula, long_consistency_data(); unit=:unit, response=:response, K=1)
    @test_throws ArgumentError gllvmTMB_check_consistency(no_data; args..., format=:text)
    @test isequal(native, gllvmTMB_check_consistency(fit; args..., format=:native))
    @test text == gllvmTMB_check_consistency(fit; args..., format="text")
    @test_throws ArgumentError gllvmTMB_check_consistency(fit; args..., format=:unknown)
    @test_throws ArgumentError(REFUSAL *
        " Use gllvmTMB_diagnose to check convergence and the fitted gradient.") gllvmTMB_check_consistency(
            fit; args..., rule=:gllvmtmb, format=:text)
    for fragment in ("n_sim: 12", "Marginal-score p-value: 0.759",
                     "This finite simulation did not detect score non-centring.")
        @test occursin(fragment, pinned("regular"))
        @test occursin(fragment, text)
    end
    @test occursin("Joint-score p-value: NA", text)
    @test occursin("Marginal bias per parameter", text)
    @test !occursin("scores = [", text)
    @test occursin("cannot establish likelihood accuracy or interval calibration", text)
    for name in keys(native.marginal_bias)
        @test occursin("  $name  ", text)
    end

    singular = gllvmTMB_check_consistency(fit; n_sim=5, seed=420, format=:text)
    for fragment in ("n_sim: 5", "Marginal-score p-value: NA (information matrix singular)",
                     "information_matrix_singular", "The information matrix could not be inverted.")
        @test occursin(fragment, pinned("singular"))
        @test occursin(fragment, singular)
    end

    controlled = merge(native, (; n_sim=24, marginal_p_value=.0123456,
        diagnostics=["marginal_score_non_centred"], flagged_parameters=["beta", "loading"],
        marginal_bias=Dict("loading" => -.70673, "beta" => .612349)))
    flagged = sprint(GLLVModels._show_gaussian_consistency, controlled)
    for fragment in ("n_sim: 24", "Marginal-score p-value: 0.0123",
                     "marginal_score_non_centred", "0.6123", "-0.7067")
        @test occursin(fragment, pinned("flagged"))
        @test occursin(fragment, flagged)
    end
    @test occursin("|standardized mean score| > 2: beta, loading", flagged)
    @test occursin("|bias| > 0.5", pinned("flagged"))
    @test occursin("Joint-score p-value: 0.00543", pinned("flagged"))
    @test occursin("Joint-score p-value: NA", flagged)
    unavailable = sprint(GLLVModels._show_gaussian_consistency, merge(native, (;
        n_sim=24, marginal_p_value=NaN, diagnostics=["marginal_p_value_unavailable"],
        marginal_bias=Dict{String,Float64}())))
    @test occursin("Marginal-score p-value: NA (unavailable", pinned("unavailable"))
    @test occursin("Marginal-score p-value: NA (unavailable)", unavailable)
    @test !occursin("Marginal bias per parameter", unavailable)
end
