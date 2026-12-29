using DelimitedFiles, GLLVModels, LinearAlgebra, Test
const GL = GLLVModels

read_table(dir,tag) = begin
    vals, header = readdlm(joinpath(dir,tag*".tsv"),'\t',Any;header=true)
    NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(vals))))
end
matrix_columns(data,keys) = hcat((Float64.(data[key]) for key in keys)...)

const wf = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
             latent(1|unit_obs,d=1,unique=true))
const lf = :(value ~ 0+response + latent(0+response|unit,d=1,unique=true) +
             latent(0+response|unit_obs,d=1,unique=true))

# Compare at the same fitted point as well as after independent fitting.
# Reconstruct conditional modes from the actual transported covariance.
function shared_point(fit, covariance, sd)
    B, W = reshape(Float64.(covariance.B),:,1), reshape(Float64.(covariance.W),:,1)
    vb, vw = Float64.(covariance.Bsd).^2, Float64.(covariance.Wsd).^2 .+ sd^2
    Y, units, groups, _ = GL._twolevel_formula_cells(
        fit.frame,fit.measured_key,fit.unit_key,fit.record_key,fit.response_key,fit.response_names)
    core = GL.TwoLevelFit(B,vb,W,vw,B*B'+Diagonal(vb),W*W'+Diagonal(vw),
                          length(groups),loglikelihood(fit),true,0)
    means, conditional, between = GL._twolevel_formula_means(Y,units,groups,core,sd^2)
    return GL._FormulaTwoLevelFit(core,fit.formula,fit.frame,fit.response_names,
        fit.unit_key,fit.record_key,fit.response_key,fit.measured_key,fit.cells,
        means,vec(conditional),between,sd^2)
end

@testset "Replicated Gaussian diagnostics and draws" begin
    for dir in ARGS, scenario in ("interior","boundary"), layout in ("wide","long")
        @testset "$scenario $layout ($dir)" begin
            tag = "$layout-$scenario"
            r(name) = read_table(dir,"$tag-$name")
            data, rf = r("data"), r("fit")
            sd = only(rf.sd)
            if layout == "wide"
                fit = gllvm(wf,data; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=sd)
            else
                labels = haskey(data,:response) ? data.response : data.trait
                fit = gllvm(lf,(; unit=data.unit,unit_obs=data.unit_obs,value=data.value,response=labels);
                            unit=:unit,unit_obs=:unit_obs,response=:response,known_sigma_eps=sd)
            end
            @test loglikelihood(fit) ≈ only(rf.ll) atol=1e-7 rtol=0
            cov = r("factors")
            reference = shared_point(fit,cov,sd)
            factor_options = (unit_levels=r("unit-levels").unit,
                              unit_obs_levels=r("record-levels").unit_obs,
                              loading_signs=(unit=sign.(cov.B[1:1]),unit_obs=sign.(cov.W[1:1])))
            draws = r("draws")
            @test predict(fit;format=:table).unit == draws.unit
            @test predict(fit;format=:table).unit_obs == draws.unit_obs
            @test predict(fit;format=:table).response == draws.response
            @test maximum(abs,Float64.(fit.frame[fit.measured_key])-Float64.(draws.observed)) < 1e-12
            expected_marginal = matrix_columns(draws,(:rm1,:rm2,:rm3))
            expected_conditional = matrix_columns(draws,(:rc1,:rc2,:rc3))
            j_marginal = simulate(reference;nsim=3,seed=33,factor_options...)
            # Test the draw stream separately from differences in the fitted mean.
            j_fixed = predict(reference;re_form=:zero)
            r_fixed = Float64.(draws.fixed)
            @test maximum(abs,j_fixed-r_fixed) < 1e-6
            innovations = (j_marginal .- j_fixed) .- (expected_marginal .- r_fixed)
            # The boundary case rounds tiny latent unique variances when they
            # are stored on the same diagonal as the known observation noise.
            bound = scenario == "boundary" ? 3e-9 : 1e-12
            @test maximum(abs,innovations) < bound
            @test simulate(reference;seed=33,factor_options...)[:,1] == j_marginal[:,1]
            @test maximum(abs, simulate(reference;nsim=3,seed=33,condition_on_RE=true)-
                                expected_conditional) < 2e-9
            @test maximum(abs, simulate(fit;nsim=3,seed=33,condition_on_RE=true)-
                                expected_conditional) < 2e-7
            @test maximum(abs, simulate(fit;nsim=3,seed=33,factor_options...)-
                                expected_marginal) < 1e-4

            rq = @test_logs (:warn,r"not informative") GL.residuals(reference;scale=:uniform,seed=33)
            rq = diagnostic_table(rq)
            rexact = r("exact")
            @test rq.var".row" == rexact.var".row"
            @test rq.unit_obs == draws.unit_obs
            @test rq.trait == rexact.trait
            @test rq.trait_id == rexact.trait_id
            @test rq.method == rexact.method
            @test rq.seed == rexact.seed
            @test rq.status == rexact.status
            @test maximum(abs,rq.cdf_lower-Float64.(rexact.cdf_lower)) < 5e-8
            @test rq.cdf_upper == rq.cdf_lower
            @test rq.u == rq.residual
            normal = @test_logs (:warn,r"not informative") GL.residuals(reference;seed=33,condition_on_RE=false)
            @test maximum(abs,diagnostic_table(normal).residual-Float64.(r("normal").residual)) < 1e-7

            report = GL.residuals(reference;type=:simulation_rank,response=["b","c"],
                                  seed=33,ndraws=4,condition_on_RE=false,factor_options...)
            rank = diagnostic_table(report)
            rank_status = diagnostic_table(report;table=:row_status)
            @test rank_status.status == r("status").status
            @test rank_status.n == r("status").n
            expected_rank = r("ranks")
            @test rank.var".row" == expected_rank.var".row"
            @test rank.unit_obs == draws.unit_obs[rank.var".row"]
            @test rank.trait == expected_rank.trait
            @test rank.method == expected_rank.method
            @test rank.status == expected_rank.status
            @test rank.nsim == expected_rank.nsim
            @test string.(rank.condition_on_RE) == lowercase.(string.(expected_rank.condition_on_RE))
            @test maximum(abs,rank.u-Float64.(expected_rank.u)) < 1e-14
            @test maximum(abs,rank.residual-Float64.(expected_rank.residual)) < 1e-12

            # The R fixture passes the numeric group keys as text and keeps
            # a missing record while applying the known parent-unit mode.
            response = ["a","b","c","a"]
            fresh = if scenario == "interior"
                (; unit=["new","1","2","2"],unit_obs=["1","5","1",missing],response)
            else
                (; unit=["new","u01","u02","u02"],unit_obs=["o001","o005","o001",missing],response)
            end
            rfresh = r("fresh")
            j_fresh = predict(reference,fresh)
            r_fresh = Float64.(rfresh.est)
            @test maximum(abs,j_fresh-r_fresh) < 1e-6
            fresh_innovations = (simulate(reference;newdata=fresh,seed=33,nsim=3) .- j_fresh) .-
                                (matrix_columns(rfresh,(:X1,:X2,:X3)) .- r_fresh)
            @test maximum(abs,fresh_innovations) < 1e-12
            unknown = merge(fresh,(unit_obs=fill("unseen",4),))
            @test_throws "unseen observation-record" simulate(fit;newdata=unknown,seed=33)
            @test_throws "unseen observation-record" predict(fit,unknown;re_form=:zero,rule=:gllvmtmb)
            @test predict(fit,unknown;re_form=:zero) == predict(fit,fresh;re_form=:zero,rule=:gllvmtmb)
            @test_throws ArgumentError GL.residuals(fit;type=:pearson)
        end
    end
end
