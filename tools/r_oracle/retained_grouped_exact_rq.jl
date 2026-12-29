using DelimitedFiles, GLLVModels, Random, Test
using Distributions: Beta, Gamma, NegativeBinomial, Poisson, cdf

const GL = GLLVModels
scalar_root, beta_root, oracle = ARGS

function table(path, delimiter)
    rows, headings = readdlm(path, delimiter, Any; header=true)
    if delimiter == ','
        columns = map(eachcol(rows)) do col
            map(x -> x == "NA" ? missing : x, col)
        end
    else
        columns = collect.(eachcol(rows))
    end
    return NamedTuple{Tuple(Symbol.(vec(headings)))}(Tuple(columns))
end

family(tag) = tag == "nb1" ? nbinom1() : tag == "nb2" ? nbinom2() :
              tag == "gamma" ? Gamma() : Beta()

function fit_table(tag, layout, policy)
    dir = tag == "beta" ? beta_root : scalar_root
    input = table(joinpath(dir, "$tag-$layout-input.csv"), ',')
    rank = tag == "nb2" ? 0 : 1
    options = (; family=family(tag), unit=:unit, keep_data=true,
               missing=miss_control(response=policy))
    tag == "gamma" && (options = merge(options, (; disp_group=:response)))
    if layout == "wide"
        form = rank == 0 ? :(responses(c,b,a) ~ 1) :
            :(responses(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=false))
        return gllvm(form, input; options...)
    end
    return gllvm(@formula(value ~ 1), input; response=:response, K=rank, options...)
end

function reference_distribution(tag, mean, dispersion)
    if tag == "nb1"
        return NegativeBinomial(mean / dispersion, inv(1 + dispersion))
    elseif tag == "nb2"
        return NegativeBinomial(dispersion, inv(1 + mean / dispersion))
    elseif tag == "gamma"
        return Gamma(dispersion, mean / dispersion)
    end
    return Beta(mean * dispersion, (1 - mean) * dispersion)
end

@testset "Pinned retained grouped family exact residuals" begin
    for tag in ("nb1","nb2","gamma","beta"), layout in ("wide","long"), policy in ("include","drop")
        fit = fit_table(tag, layout, policy)
        @test nobs(fit) == 355
        prefix = joinpath(oracle, "$tag-$layout-$policy")
        reference = table(prefix * ".tsv", '\t')
        Random.seed!(481)
        expected_next = rand()
        Random.seed!(481)
        result = residuals(fit; type=:randomized_quantile, response=["a","c"],
                           scale=:uniform, seed=173)
        @test rand() == expected_next
        rows = diagnostic_table(result)
        for key in (Symbol(".row"), :trait, :trait_id, :family_id, :family, :link_id,
                    :observed, :status, :scale, :method, :seed)
            @test rows[key] == reference[key]
        end
        ok = rows.status .== "ok"
        @test ismissing.(rows.u) == .!ok
        @test ismissing.(rows.residual) == .!ok
        cells = GL._retained_report_rows(fit)[rows.var".row"]
        @test fit.units[cld.(cells, 3)] == reference.unit
        mean = predict(fit)[cells[ok]]
        parameter = GL._bridge_grouped_dispersion(fit.fit)[rows.trait_id[ok]]
        distributions = reference_distribution.(Ref(tag), mean, parameter)
        counts = tag in ("nb1","nb2")
        y = rows.observed[ok]
        @test maximum(abs, cdf.(distributions, y) .- rows.cdf_upper[ok]) < 1e-13
        @test maximum(abs, cdf.(distributions, counts ? y .- 1 : y) .- rows.cdf_lower[ok]) < 1e-13
        @test all(ismissing, rows.cdf_lower[.!ok])
        @test all(ismissing, rows.cdf_upper[.!ok])
        gap = maximum(maximum(abs, rows[k][ok] .- reference[k][ok])
                      for k in (:cdf_lower,:cdf_upper,:u,:residual))
        @info "Paired retained CDF gap" tag layout policy gap
        @test gap < 1e-4
        counts || @test isequal(rows.cdf_lower, rows.cdf_upper)

        plot = predictive_check(fit; response="c", seed=173)
        points = table(prefix * ".qq", '\t')
        panel = only(plot.panels)
        @test panel.label == "c"
        @test maximum(abs, panel.theoretical .- points.x) < 1e-12
        @test maximum(abs, panel.sample .- points.y) < 2e-3
        @test occursin("residual Q–Q", repr(MIME"image/svg+xml"(),plot))
    end
end
