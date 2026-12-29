using GLLVModels, DelimitedFiles, Test
using Distributions: Normal, Logistic, quantile

root = only(ARGS)
wide_formula = :(responses(c, a, b) ~ 1)
long_formula = @formula(value ~ 1)
labels = ["a", "b", "c"]
for masked in (false, true), family in (ordinal_probit(), ordinal_logit())
    logit = family isa OrdinalLogit
    key = string(logit ? "logit" : "probit", "-", masked ? "masked" : "complete")
    @testset "Fixed ordinal wide and long: $key" begin
        cols = (
            a = Union{Missing,Int}[fill(1, 110); fill(2, 90)],
            b = Union{Missing,Int}[fill(1, 40); fill(2, 65); fill(3, 95)],
            c = Union{Missing,Int}[fill(1, 24); fill(2, 41); fill(3, 81); fill(4, 54)],
        )
        if masked
            cols.a[125] = cols.b[5] = cols.b[160] = cols.c[87] = missing
            for col in values(cols)
                col[170] = missing
            end
        end
        wide = (; unit=1:200, cols...)
        Y = permutedims(hcat(cols.a, cols.b, cols.c))
        wide_order = [3, 1, 2]
        Y_wide = Y[wide_order, :]
        long = (; unit=reverse(repeat(1:200; inner=3)),
                response=reverse(repeat(labels, 200)), value=reverse(vec(Y)))
        fit_wide = gllvm(wide_formula, wide; family, unit=:unit)
        fit_long = gllvm(long_formula, long; family, K=0, response=:response, unit=:unit)
        @test fit_wide isa OrdinalPerTraitFit && fit_long isa OrdinalPerTraitFit
        @test fit_wide.converged && fit_long.converged
        @test fit_wide.C == fit_long.C[wide_order] == [4, 2, 3]
        @test fit_wide.link isa (logit ? LogitLink : ProbitLink)
        @test size(fit_wide.Λ, 2) == size(fit_long.Λ, 2) == 0
        likelihood, _ = readdlm(joinpath(root, "pin", "$key-lik.csv"), ',', Float64; header=true)
        @test likelihood[1, 1] == count(!ismissing, Y)
        @test loglikelihood(fit_wide) ≈ likelihood[1, 2] atol=1e-6 rtol=0
        @test loglikelihood(fit_long) ≈ likelihood[1, 3] atol=1e-6 rtol=0
        reference_link = Float64[]
        for col in eachrow(Y)
            observed = collect(skipmissing(col))
            prob = count(==(1), observed) / length(observed)
            push!(reference_link, -quantile(logit ? Logistic() : Normal(), prob))
        end
        for (layout, fit, grid, order) in (("wide", fit_wide, Y_wide, wide_order),
                                           ("long", fit_long, Y, [1, 2, 3]))
            @test fit.β ≈ reference_link[order] atol=3e-5 rtol=0
            pred = predict(fit, grid; type=:link)
            @test all(isfinite, pred)
            @test maximum(abs, pred .- reference_link[order]) < 3e-5
            for suffix in ("rows", "cuts", "lik")
                file = suffix == "lik" ? "$key-lik.csv" : "$key-$layout-$suffix.csv"
                @test read(joinpath(root,"pin",file)) == read(joinpath(root,"naming",file))
            end
            rows, _ = readdlm(joinpath(root,"pin","$key-$layout-rows.csv"), ',', Any; header=true)
            lab_to_index = Dict(name => i for (i, name) in enumerate(labels[order]))
            @test size(rows, 1) == count(!ismissing, grid)
            @test all(eachrow(rows)) do row
                location = CartesianIndex(lab_to_index[row[2]], Int(row[1]))
                grid[location] == row[3] && abs(pred[location] - row[4]) < 3e-5
            end
            cuts = extract_cutpoints(fit, grid; response_names=labels[order])
            rows_cuts, _ = readdlm(joinpath(root,"pin","$key-$layout-cuts.csv"), ',', Any; header=true)
            cut_order = sortperm(collect(zip(cuts.response, cuts.cutpoint_index)))
            @test cuts.response[cut_order] == rows_cuts[:, 1]
            @test cuts.cutpoint_index[cut_order] == rows_cuts[:, 2]
            @test cuts.tau_estimate[cut_order] ≈ Float64.(rows_cuts[:, 4]) atol=3e-5 rtol=0
            @test cuts.tau_se[cut_order] ≈ Float64.(rows_cuts[:, 5]) atol=1e-5 rtol=0
        end
    end
end
