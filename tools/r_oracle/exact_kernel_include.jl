using DelimitedFiles, GLLVModels, LinearAlgebra, Test

pin, candidate = ARGS
read_table(path, name) = begin
    data, header = readdlm(joinpath(path, name * ".tsv"), '\t', Any; header=true)
    NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(data)))
end
input = read_table(pin, "data")
values = Float64.(input.value)
units = unique(String.(input.unit))
n = length(units)
long = (unit=String.(input.unit), response=String.(input.response), value=values)
wide = (unit=units, t1=values[1:n], t2=values[n+1:2n], t3=values[2n+1:3n])
K_phy = readdlm(joinpath(pin, "K_phy.tsv"), Float64)
K_tip = readdlm(joinpath(pin, "K_tip.tsv"), Float64)
V = readdlm(joinpath(pin, "V.tsv"), Float64)
order = sortperm(collect(zip(long.unit, long.response)))
V_wide = V[order, order]
lf = :(value ~ 0 + response +
       kernel_latent(unit, K=K_phy, name="phy", unique=true) +
       kernel_latent(unit, K=K_tip, name="tip", unique=true) + meta_V(V))
wf = :(responses(t1,t2,t3) ~ 1 +
       kernel_latent(unit, K=K_phy, name="phy", unique=true) +
       kernel_latent(unit, K=K_tip, name="tip", unique=true) + meta_V(V_wide))
no_V = :(value ~ 0 + response +
         kernel_latent(unit, K=K_phy, name="phy", unique=true) +
         kernel_latent(unit, K=K_tip, name="tip", unique=true))
controls = (; known_sigma_eps=0, unit=:unit, kernel_env=(; K_phy, K_tip),
            kernel_labels=units)
include_responses = miss_control(response="include")

function compare(name, fit)
    for path in (pin, candidate)
        ref = read_table(path, name * "-fit")
        @test nobs(fit) == only(ref.nobs)
        @test dof(fit) == only(ref.dof)
        @test dof_residual(fit) == only(ref.nobs) - only(ref.dof)
        @test loglikelihood(fit) ≈ only(ref.ll) atol=2e-7 rtol=0
        frame = GLLVModels.modelframe(fit)
        frame_ref = read_table(path, name * "-frame")
        @test length(frame.value) == only(ref.nframe)
        @test frame.response == frame_ref.response
        @test frame.value ≈ Float64.(first(frame_ref)) atol=1e-12 rtol=0
        X = readdlm(joinpath(path, name * "-design.tsv"), Float64)
        @test size(GLLVModels.modelmatrix(fit), 1) == only(ref.nmat)
        @test GLLVModels.modelmatrix(fit) == X
        pred = predict(fit; format=:table)
        pred_ref = read_table(path, name * "-prediction")
        @test pred.unit == pred_ref.unit
        @test pred.response == pred_ref.response
        @test maximum(abs, pred.est - Float64.(pred_ref.estimate)) < 8e-5
        @test fitted(fit) == pred.est == predict(fit; re_form=:zero)
        @test length(fitted(fit)) == only(ref.fitted)
        for tier in ("phy", "tip")
            ref_sigma = readdlm(joinpath(path, "$name-$tier-sigma.tsv"), Float64)
            @test maximum(abs, Matrix(extract_Sigma(fit; level=tier).Sigma) - ref_sigma) < 2e-4
        end
    end
end

@testset "Exact paired Gaussian likelihood with retained missing responses" begin
    for (single, prefix) in ((false, ""), (true, "single-"))
        mask = (long.unit .== units[4]) .& (single ? (long.response .== "t1") : true)
        long_in = merge(long, (; value=ifelse.(mask, missing, long.value)))
        wide_mask = collect(eachindex(units)) .== 4
        w_t1 = ifelse.(wide_mask, missing, wide.t1)
        wide_in = single ? merge(wide, (; t1=w_t1)) :
            merge(wide, (; t1=w_t1, t2=ifelse.(wide_mask, missing, wide.t2),
                          t3=ifelse.(wide_mask, missing, wide.t3)))
        l = gllvm(lf,long_in; controls..., known_V=V, missing=include_responses,
                  weights=ones(length(mask)))
        w = gllvm(wf,wide_in; controls..., known_V=V_wide, missing=include_responses,
                  weights=ones(n))
        compare(prefix * "long", l)
        compare(prefix * "wide", w)
        @test loglikelihood(l) ≈ loglikelihood(w) atol=1e-8 rtol=0
        @test all(isfinite, fitted(l)[mask])
        @test length(fitted(w)) - nobs(w) == count(mask)
        if single
            @test_throws "finite" gllvm(wf,wide_in; controls..., known_V=V_wide,
                missing=include_responses, weights=[ones(3); Inf; ones(n-4)])
            without_covariance = gllvm(no_V,long_in; controls..., missing=include_responses)
            compare("no-V", without_covariance)
        else
            masked_weights = ones(length(mask))
            masked_weights[4] = Inf
            l_mask = gllvm(lf,long_in; controls..., known_V=V,
                missing=include_responses, weights=masked_weights)
            w_mask = gllvm(wf,wide_in; controls..., known_V=V_wide,
                missing=include_responses, weights=[ones(3); Inf; ones(n-4)])
            @test fitted(l_mask) == fitted(l)
            @test fitted(w_mask) == fitted(w)
            keep = findall(!, mask)
            drop = gllvm(lf,long_in; controls..., known_V=V[keep, keep],
                         weights=Float64.(.!mask))
            compare("drop", drop)
            @test loglikelihood(drop) ≈ loglikelihood(l) atol=1e-8 rtol=0
            @test fitted(drop) ≈ fitted(l)[keep] atol=1e-7 rtol=0
            @test_throws "input response position" gllvm(lf,long_in; controls...,
                known_V=V[keep, keep], missing=include_responses)
            @test_throws "unit weights" gllvm(lf,long_in; controls..., known_V=V,
                missing=include_responses, weights=Float64.(.!mask))
            V_bad = copy(V)
            V_bad[4,4] = -1
            @test_throws "positive semidefinite" gllvm(lf,long_in; controls...,
                known_V=V_bad, missing=include_responses)
        end
    end
    absent_long = merge(long, (; value=ifelse.(long.response .== "t3", missing, long.value)))
    absent_wide = merge(wide, (; t3=fill(missing, n)))
    @test_throws "Measure each response" gllvm(lf,absent_long; controls...,
        known_V=V, missing=include_responses)
    @test_throws "Measure each response" gllvm(wf,absent_wide; controls...,
        known_V=V_wide, missing=include_responses)

    measured_long = long.response .!= "t3"
    measured_wide = measured_long[order]
    @test_throws "Measure each response" gllvm(lf,absent_long; controls...,
        known_V=V[measured_long, measured_long])
    @test_throws "Measure each response" gllvm(wf,absent_wide; controls...,
        known_V=V_wide[measured_wide, measured_wide])
    null_pattern = Matrix{Float64}(I,n,n)
    differences = copy(null_pattern)
    differences[4,4] = 2
    dependent = merge(controls, (; kernel_env=(K_phy=null_pattern, K_tip=differences)))
    missing_unit = merge(long, (; value=ifelse.(long.unit .== units[4], missing, values)))
    @test_throws "distinct covariance patterns" gllvm(lf,missing_unit; dependent...,
        known_V=V, missing=include_responses)
    too_few = (long.response .== "t1") .& (long.unit .!= units[1])
    value = ifelse.(too_few, missing, values)
    @test_throws "distinct covariance patterns" gllvm(lf,merge(long,(;value)); controls...,
        known_V=V, missing=include_responses)

end
