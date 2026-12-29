# After running the R oracle in each pinned environment, pass runtime and both output dirs.
using DelimitedFiles, GLLVModels, Test
using Distributions: Poisson, Binomial, Beta, Gamma

runtime, references... = ARGS

function prediction_se_panel(runtime, tag, layout)
    folder, name = if tag == "poisson"
        "poisson-training-frame-1229", layout
    elseif tag in ("bernoulli", "grouped")
        "binomial-training-frame-1229", tag == "bernoulli" ? "bernoulli-$layout" : layout
    else
        tag == "beta" ? "beta-training-frame-1229" : "scalar-training-frame-1229", "$tag-$layout-input"
    end
    raw, cols = readdlm(joinpath(runtime, folder, "pin", name * ".csv"), ',', Any; header = true)
    keys = Tuple(Symbol.(vec(cols)))
    measurement = tag in ("beta", "gamma") ? Float64 : Int
    values = map(eachindex(keys)) do j
        key = keys[j]
        key === :unit && return Int.(raw[:, j])
        key === :response && return String.(raw[:, j])
        return [x == "NA" ? missing : measurement(x) for x in raw[:, j]]
    end
    return NamedTuple{keys}(Tuple(values))
end

function prediction_se_fit(panel, tag, layout, rank, policy)
    family = if tag == "poisson"
        Poisson()
    elseif tag in ("bernoulli", "grouped")
        Binomial()
    elseif tag == "nb1"
        nbinom1()
    elseif tag == "nb2"
        nbinom2()
    else
        tag == "beta" ? Beta() : Gamma()
    end
    options = (; family, unit = :unit, keep_data = true, missing = miss_control(response = policy))
    tag == "gamma" && (options = merge(options, (; disp_group = :response)))
    if layout == "wide"
        lhs = tag == "grouped" ? :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af))) :
              :(responses(c, b, a))
        rhs = rank == 1 ? :(1 + latent(1 | unit, d = 1, unique = false)) : 1
        return gllvm(Expr(:call, :~, lhs, rhs), panel; options...)
    end
    formula = tag == "grouped" ? :(cbind(value, failure) ~ 1) :
              tag == "poisson" ? @formula(count ~ 1) : @formula(value ~ 1)
    return gllvm(formula, panel; K = rank, response = :response, options...)
end

cases = [(tag, layout, 0, layout == "wide" ? "include" : "drop")
         for tag in ("poisson", "bernoulli", "grouped", "nb1", "nb2", "beta", "gamma")
         for layout in ("wide", "long")]
append!(cases, [("grouped", "wide", 1, "drop"), ("poisson", "long", 1, "include"),
                ("beta", "long", 1, "include")])

@testset "Retained non-Gaussian training standard errors" begin
    for (tag, layout, rank, policy) in cases
        panel = prediction_se_panel(runtime, tag, layout)
        fit = prediction_se_fit(panel, tag, layout, rank, policy)
        @test fit.fit.converged
        @test nobs(fit) == (tag == "grouped" ? 353 : 355)
        response_key = layout == "wide" ? :trait : :response
        for (selector, suffix) in ((:all, "all"), (:zero, "zero"))
            link = predict(fit; re_form = selector, se_fit = true, type = :link, format = :r_table)
            response = predict(fit; re_form = selector, var"se.fit" = true, type = :response,
                               format = :r_table)
            means = fitted(fit; re_form = selector, se_fit = true, format = :r_table)
            @test means == response
            @test propertynames(link) == (:unit, response_key, :est, Symbol("se.fit"))
            @test response.unit == link.unit
            @test response[response_key] == link[response_key]
            @test length(link.est) == (policy == "include" ? 360 : nobs(fit))
            derivative = tag in ("bernoulli", "grouped", "beta") ?
                         response.est .* (1 .- response.est) : response.est
            @test response.var"se.fit" ≈ link.var"se.fit" .* derivative
            for folder in references
                ref = readdlm(joinpath(folder,"$tag-$layout-$rank-$policy-$suffix.tsv"),
                             '\t',Any;skipstart=1)
                @test link.unit == ref[:, 1]
                @test link[response_key] == ref[:, 2]
                for ((estimate, error), offset) in (((link.est, link.var"se.fit"), 3),
                                                     ((response.est, response.var"se.fit"), 4))
                    gap = maximum(abs.(error .- ref[:, offset+2]))
                    @info "Retained training SE comparison" tag layout rank selector offset gap
                    @test all(isapprox.(estimate, ref[:, offset]; atol=1e-4,rtol=1e-4))
                    @test all(isapprox.(error, ref[:, offset+2]; atol=1e-5,rtol=1e-4))
                end
            end
        end
        @test_throws ArgumentError predict(fit; newdata=(unit=[17],response=["a"]), se_fit=true)
    end
end
