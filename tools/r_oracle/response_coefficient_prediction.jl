module ResponseCoefficientPredictionOracle

using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
read_table(file, type = Any) = readdlm(joinpath(out, file * ".csv"), ',', type; header = true)
values(rows) = map(x -> x isa Real ? Float64(x) : missing, rows)
same_estimates(actual, expected) =
    ismissing.(actual) == ismissing.(expected) &&
    all(isapprox(a, b; atol = 2e-6, rtol = 0) for (a, b) in zip(skipmissing(actual), skipmissing(expected)))
K, headings = read_table("kernel", Float64)
labels = String.(vec(headings))
raw, _ = read_table("varied-basis-missing-training")
training = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]),
             x_var = Float64.(raw[:, 7]), value = values(raw[:, 5]))
newrows, _ = read_table("coef-predict-newdata")
fresh = (; unit = Int.(newrows[:, 1]), response = String.(newrows[:, 2]),
         x_var = values(newrows[:, 3]))

@testset "Gaussian coefficient prediction on training and fresh rows" begin
    for kind in ("iid", "kernel", "slope")
        formula, options = if kind == "iid"
            :(value ~ 1 + x_var + column_coef(1 + x_var | response)), (;)
        elseif kind == "kernel"
            :(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58)),
            (; kernel_env = (; K), kernel_labels = labels)
        else
            :(value ~ 1 + x_var + kernel_slope(x_var | response, K = K)),
            (; kernel_env = (; K), kernel_labels = labels)
        end
        for policy in ("drop", "include")
            key = "$kind-$policy"
            fit = gllvm(formula, training; options..., missing = miss_control(response = policy))
            conditional = predict(fit)
            fixed = predict(fit; re_form = :zero)
            for (view, actual) in (("training", conditional), ("training-fixed", fixed))
                expected, _ = read_table("coef-predict-$key-$view")
                @test propertynames(actual) == (:unit, :response, :est)
                @test actual.unit == Int.(expected[:, 1])
                @test actual.response == String.(expected[:, 2])
                expected_est = values(expected[:, 3])
                @test same_estimates(actual.est, expected_est)
                println(key, " ", view, " delta=", maximum(abs, skipmissing(actual.est - expected_est)))
            end
            @test conditional.est == fitted(fit)
            @test predict(fit; re_form = :(~0), type = "response") == fixed
            @test predict(fit; var"re.form" = missing, var"se.fit" = false) == fixed
            expected, _ = read_table("coef-predict-$key-fresh")
            actual = @test_logs (:warn, r"Fresh predictions omit") predict(fit, fresh)
            silent = @test_logs predict(fit; newdata = fresh, re_form = :zero)
            @test propertynames(actual) == (:unit, :response, :x_var, :est)
            @test actual.unit == fresh.unit
            @test actual.response == fresh.response
            @test isequal(actual, silent)
            @test same_estimates(actual.est, values(expected[:, 4]))
            @test_throws ArgumentError predict(fit; se_fit = true)
            @test_throws ArgumentError predict(fit, fresh; var"se.fit" = true)
            fit_se = gllvm(formula, training; options..., missing = miss_control(response = policy), se = true)
            fixed_se = predict(fit_se; re_form = :zero, se_fit = true)
            conditional_se = predict(fit_se; type = :response, var"se.fit" = true)
            @test propertynames(fixed_se) == (:unit, :response, :est, :se_fit)
            @test propertynames(conditional_se) == (:unit, :response, :est, Symbol("se.fit"))
            @test fixed_se.se_fit == conditional_se.var"se.fit"
            @test conditional_se.est == conditional.est
            @test fixed_se.est == fixed.est
            @test loglikelihood(fit_se) == loglikelihood(fit)
            @test_throws ArgumentError predict(fit_se, fresh; se_fit = true)
            @test_throws ArgumentError predict(fit_se; se_fit = true, var"se.fit" = true)
            for (view, actual, errors) in (("training-fixed-se", fixed_se, fixed_se.se_fit),
                                           ("training-se", conditional_se, conditional_se.var"se.fit"))
                expected_training, _ = read_table("coef-predict-$key-$view")
                @test actual.unit == Int.(expected_training[:, 1])
                @test actual.response == String.(expected_training[:, 2])
                @test same_estimates(actual.est, values(expected_training[:, 3]))
                delta = maximum(abs, errors - Float64.(expected_training[:, 4]))
                println(key, " ", view, " SE delta=", delta)
                @test delta < 5e-6
            end
            @test_throws ArgumentError predict(fit; re_form = :zero, var"re.form" = :all)
            @test_throws ArgumentError predict(fit, fresh; newdata = fresh)
            @test_throws ArgumentError predict(fit, (; x_var = [0.2], response = ["new"]); re_form = :zero)
            @test length(predict(fit, (; x_var = [0.2]); re_form = :zero).est) == 1
            println(key, " prediction delta=", maximum(abs, skipmissing(actual.est - values(expected[:, 4]))))
        end
    end
end

@testset "Gaussian response metadata and stored factor coding" begin
    folder = joinpath(out, "wide-reference-interleaved")
    wide_rows, wide_names = readdlm(joinpath(folder, "wide.csv"), ',', Float64; header = true)
    wide = NamedTuple{Tuple(Symbol.(vec(wide_names)))}(Tuple(eachcol(wide_rows)))
    metadata = first(readdlm(joinpath(folder, "metadata.csv"), ',', String; header = true))
    column_data = (; response = metadata[:, 1], pathway = metadata[:, 2])
    rows, _ = read_table("coef-predict-newdata-pathway")
    fresh = (; unit = Int.(rows[:, 1]), response = String.(rows[:, 2]),
             x = values(rows[:, 3]), pathway = String.(rows[:, 4]))
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    fw = gllvm(:($lhs ~ 0 + pathway + pathway & x + column_coef(1 + x | response)),
               wide; column_data)
    base, _ = read_table("training")
    long = (; unit = Int.(base[:, 1]), response = String.(base[:, 2]),
            x = Float64.(base[:, 3]), value = Float64.(base[:, 5]))
    fl = gllvm(:(value ~ 1 + pathway + pathway & x + column_coef(1 + x | response)),
               long; column_data)
    for (fit, name) in ((fw, "wide-pathway"), (fl, "long-factor"))
        expected, _ = read_table("coef-predict-$name-fresh")
        actual = predict(fit, fresh; re_form = :zero)
        @test same_estimates(actual.est, values(expected[:, 5]))
        @test ismissing(actual.est[end])
        @test_throws ArgumentError predict(fit, (; fresh.unit, fresh.response, fresh.x); re_form = :zero)
        @test_throws ArgumentError predict(fit, (; fresh..., pathway = ["C4", "new", "C4"]); re_form = :zero)
    end
    @test_throws ArgumentError predict(fw, (; fresh.unit, fresh.x, fresh.pathway); re_form = :zero)
end

end
