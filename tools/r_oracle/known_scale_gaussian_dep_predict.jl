using GLLVModels, DelimitedFiles, LinearAlgebra, Test

length(ARGS) == 3 || error("Usage: known_scale_gaussian_dep_predict.jl INPUT PIN_DIR NAMING_DIR")
input, pin, candidate = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
data = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
labels = ["a","b","c","d"]
p, n = length(labels), length(data.unit)
long = map(reverse, (unit=repeat(data.unit, p), response=repeat(labels; inner=n),
                     value=vcat(data.a,data.b,data.c,data.d)))
legacy_long = (; long.unit, trait=long.response, long.value)
wf = :(responses(a,b,c,d) ~ 1 + dep(1 | unit))
lf = :(value ~ 0 + response + dep(0 + response | unit))
legacy = :(value ~ 0 + trait + dep(0 + trait | unit))
function comparison(report, path)
    cells, header = readdlm(path, '\t', Any; header=true)
    @test keys(report) == Tuple(Symbol.(vec(header)))
    @test length(report.est) == size(cells,1)
    for (j,key) in enumerate(keys(report))
        column = report[key]
        if key in (:est, Symbol("se.fit"))
            masked = cells[:,j] .== "NA"
            @test ismissing.(column) == masked
            valid = .!masked
            atol = key === :est ? 1e-6 : 1e-8
            @test all(abs.(Float64.(column[valid]) - Float64.(cells[valid,j])) .< atol)
        else
            labels = map(v -> ismissing(v) ? "NA" : v isa Bool ? uppercase(string(v)) : string(v), column)
            @test labels == string.(cells[:,j])
        end
    end
end

@testset "Known-SD Gaussian dep predictions" begin
    fwide = gllvm(wf, data; known_sigma_eps=.3)
    flong = gllvm(lf, long; known_sigma_eps=.3)
    flegacy = gllvm(legacy, legacy_long; trait=:trait, known_sigma_eps=.3)
    units = repeat([data.unit[4], data.unit[2], maximum(data.unit)+1], 2)
    fresh_response = repeat(["d","b"]; inner=3)
    fresh = (; unit=units, response=fresh_response)
    for (oracle, wide, fitted_long, key) in ((pin, fwide, flegacy, :trait),
                                              (candidate, fwide, flong, :response))
        for (layout, fit, column) in (("wide",wide,:trait), ("long",fitted_long,key))
            newdata = NamedTuple{(:unit,column)}((units, fresh_response))
            for (suffix, re_form) in (("all",:all), ("fixed",:zero))
                train = predict(fit; re_form, se_fit=true, format=:r_table)
                comparison(train, joinpath(oracle, "$layout-train-$suffix.tsv"))
                fitted_train = fitted(fit; format=:r_vector, re_form, se_fit=true)
                @test fitted_train.est == train.est
                @test fitted_train.se_fit == train[Symbol("se.fit")]
                @test fitted(fit; format=:r_vector, re_form) == train.est
                predicted = predict(fit, newdata; re_form, type="response", format=:r_table)
                comparison(predicted, joinpath(oracle, "$layout-fresh-$suffix.tsv"))
            end
            data_for(keys, columns) = NamedTuple{keys}(columns)
            edges = (
                ("missing_unit", data_for((:unit,column), ([missing],["a"])), :all),
                ("missing_response", data_for((:unit,column), ([1],[missing])), :all),
                ("boolean_unit", data_for((:unit,column), ([true],["a"])), :all),
                ("omitted_unit", data_for((column,), (["a"],)), :zero),
                ("existing_est", data_for((:est,:unit,column), ([99],[1],["a"])), :all),
            )
            for (key,input,re_form) in edges
                result = if key=="existing_est"
                    @test_logs (:info,r"Replacing") predict(fit,input; format=:r_table,re_form)
                else
                    predict(fit,input; format=:r_table,re_form)
                end
                comparison(result, joinpath(oracle,"$layout-edge-$key.tsv"))
            end
            if layout=="wide"
                input = (unit=[1],trait=["a"],response=["d"])
                comparison(predict(fit,input;format=:r_table),
                           joinpath(oracle,"wide-edge-both_labels.tsv"))
                @test predict(fit,input).est == [predict(fit)[4,1]]
            end
        end
    end
    C = Matrix(extract_Sigma(fwide).Sigma) + .3^2 * I
    β = coef(fwide)
    B = Matrix(extract_Sigma(fwide).Sigma)
    conditional = β .+ B * (C \ (permutedims(raw[:,2:end]) .- β))
    @test predict(fwide) ≈ conditional atol=1e-12 rtol=0
    @test predict(fwide; type="link") == predict(fwide)
    @test predict(flong) == predict(fwide)
    @test fitted(flong) == predict(flong)
    @test predict(fwide; re_form=:zero) == repeat(β; outer=(1,n))
    native_se = predict(fwide; var"se.fit"=true, re_form=:all)
    @test native_se.est == predict(fwide)
    @test native_se.se_fit ≈ repeat(sqrt.(diag(C)/n); outer=(1,n)) atol=1e-14 rtol=0
    @test predict(fwide; se_fit=true, re_form=:zero).se_fit == native_se.se_fit
    native_long = predict(flong; format=:table)
    @test native_long.unit == long.unit && native_long.response == long.response

    fresh_table = predict(flong; newdata=fresh)
    @test fresh_table == predict(fwide,fresh)
    @test fresh_table.est[[3,6]] == β[[4,2]]
    @test predict(fwide,(unit=string.(units), trait=fresh_response)).est == fresh_table.est
    extra = merge(fresh, (; sample_id=1:6))
    @test keys(predict(flong, extra; format=:r_table)) == (:unit,:response,:sample_id,:est)
    @test isempty(predict(fwide,(unit=Int[],response=String[])).est)

    all_floor = gllvm(wf,data; known_sigma_eps=10.0)
    @test predict(all_floor) == predict(all_floor; re_form=:zero)
    @test all(==(10 / sqrt(n)), predict(all_floor; se_fit=true).se_fit)
    alternate = gllvm(:(value ~ 0 + label + dep(0 + label | cluster)),
        (value=long.value, label=long.response, cluster=long.unit);
        response=:label, unit=:cluster, known_sigma_eps=.3)
    @test keys(predict(alternate; format=:r_table)) == (:cluster,:label,:est)
    @test predict(alternate,(cluster=units, label=fresh_response)).est == fresh_table.est

    @test_throws ArgumentError predict(fwide,fresh; se_fit=true)
    @test_throws ArgumentError predict(fwide,fresh; newdata=fresh)
    @test_throws ArgumentError predict(fwide; re_form=:invalid)
    @test_throws ArgumentError predict(fwide; type=:invalid)
    @test_throws ArgumentError predict(fwide; format=missing)
    @test_throws ArgumentError predict(fwide; format=:invalid)
    @test_throws ArgumentError predict(fwide; se_fit=1)
    @test_throws ArgumentError predict(fwide; se_fit=true, var"se.fit"=true)
    @test_throws ArgumentError predict(fwide,(unit=units,))
    @test_throws ArgumentError predict(fwide,(response=fresh_response,))
    @test predict(fwide,(unit=[missing],response=["a"])).est == β[1:1]
    @test predict(fwide,(response=["a"],); re_form=:zero).est == β[1:1]
    @test_throws ArgumentError predict(fwide,(unit=[1],response=["unknown"]))

end
