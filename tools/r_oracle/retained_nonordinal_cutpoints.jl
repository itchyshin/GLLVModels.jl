# Pass the runtime root and a pinned R output TSV.
using DelimitedFiles, GLLVModels, Logging, Test
using Distributions: Binomial, Beta, Gamma

runtime, oracle = ARGS
rows = readdlm(oracle, '\t', Any; skipstart = 1)
schema = (trait = String[], cutpoint_index = Int[], cutpoint_label = String[],
          tau_estimate = Float64[], tau_se = Float64[])

function retained_cutpoint_input(runtime, tag, layout)
    folder, name = if tag in ("bernoulli", "grouped")
        "binomial-training-frame-1229", tag == "bernoulli" ? "bernoulli-$layout" : layout
    else
        tag == "beta" ? "beta-training-frame-1229" : "scalar-training-frame-1229", "$tag-$layout-input"
    end
    values, names = readdlm(joinpath(runtime, folder, "pin", name * ".csv"), ',', Any; header = true)
    keys = Tuple(Symbol.(vec(names)))
    measurement = tag in ("gamma", "beta") ? Float64 : Int
    columns = map(eachindex(keys)) do j
        keys[j] === :unit && return Int.(values[:, j])
        keys[j] === :response && return String.(values[:, j])
        return [v == "NA" ? missing : measurement(v) for v in values[:, j]]
    end
    return NamedTuple{keys}(columns)
end

function retained_cutpoint_fit(data, tag, layout, rank, policy, ridge)
    family = if tag in ("bernoulli", "grouped")
        Binomial()
    elseif tag == "beta"
        Beta()
    elseif tag == "gamma"
        Gamma()
    else
        tag == "nb1" ? nbinom1() : nbinom2()
    end
    options = (; family, keep_data = true, unit = :unit, missing = miss_control(response = policy))
    tag == "gamma" && (options = merge(options, (; disp_group = :response)))
    isfinite(ridge) && (options = merge(options, (; loading_ridge = ridge)))
    if layout == "wide"
        lhs = tag == "grouped" ? :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af))) :
            :(responses(c, b, a))
        rhs = rank == 1 ? :(1 + latent(1 | unit, d = 1, unique = false)) : 1
        return gllvm(Expr(:call, :~, lhs, rhs), data; options...)
    end
    formula = tag == "grouped" ? :(cbind(value, failure) ~ 1) : @formula(value ~ 1)
    return gllvm(formula, data; K = rank, response = :response, options...)
end

@testset "Retained nonordinal cutpoint and residual count reports" begin
    for (tag, layout, rank, policy, measured, residual_df, status, objective, ridge) in eachrow(rows)
        data = retained_cutpoint_input(runtime, tag, layout)
        fit = retained_cutpoint_fit(data, tag, layout, rank, policy, ridge)
        @test fit.fit.converged
        @test status == "converged"
        @test nobs(fit) == measured == size(modelmatrix(fit), 1)
        @test dof_residual(fit) == residual_df
        if isfinite(ridge)
            @test fit.fit.loading_ridge == ridge
            @test sum(abs2, fit.fit.Λ) / (2ridge^2) > 0
        else
            @test loglikelihood(fit) ≈ objective atol=1e-5 rtol=0
        end
        @test_throws MethodError extract_cutpoints(fit)
        @test_throws ArgumentError extract_cutpoints(fit; format = :table)
        for quiet in (false, true)
            got = @test_logs min_level=Logging.Info extract_cutpoints(fit; format = :r, quiet)
            @test got == schema
            @test eltype.(values(got)) == eltype.(values(schema))
        end
    end
end
