module ResponseCoefficientResidualOracle

using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
read_table(file, type = Any) = readdlm(joinpath(out, file * ".csv"), ',', type; header = true)
K, headings = read_table("kernel", Float64)
labels = String.(vec(headings))
measure(x) = x isa Real ? Float64(x) : missing
raw, _ = read_table("varied-basis-missing-training")
training = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]),
             x_var = Float64.(raw[:, 7]), value = measure.(raw[:, 5]))

function check_rows(rows, name)
    expected, heading = read_table(name)
    @test string.(collect(keys(rows))) == vec(heading)
    @test length(rows.status) == size(expected, 1)
    for (j, key) in enumerate(keys(rows))
        column = rows[key]
        if key in (:observed, :cdf_lower, :cdf_upper, :u, :residual)
            absent = expected[:, j] .== "NA"
            @test ismissing.(column) == absent
            @test all(isapprox(a, b; atol = 2e-6, rtol = 0) for
                (a, b) in zip(skipmissing(column), Float64.(expected[.!absent, j])))
        else
            @test column == expected[:, j]
        end
    end
end

@testset "Pinned Gaussian response-coefficient residuals" begin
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
            key = "coef-residual-$kind-$policy"
            fit = gllvm(formula, training; options..., missing = miss_control(response = policy))
            report = residuals(fit; seed = 59)
            check_rows(diagnostic_table(report), "$key-normal")
            check_rows(diagnostic_table(residuals(fit; scale = "uniform", seed = 59)), "$key-uniform")
            selected = diagnostic_table(residuals(fit; response = "r01", seed = 59))
            check_rows(selected, "$key-selected")
            @test isequal(selected, diagnostic_table(residuals(fit; trait = "r01", seed = 59)))
            @test isequal(diagnostic_table(report),
                diagnostic_table(residuals(fit; seed = 59, condition_on_RE = false, nsim = 20)))
            @test diagnostic_table(report; table = :row_status).n ==
                (policy == "drop" ? [267] : [21, 267])
            @test only(diagnostic_table(report; table = :fit_health_status).status) == "PASS"
            @test_throws ArgumentError residuals(fit; type = :unknown)
            @test_throws ArgumentError residuals(fit; response = "unseen")
            @test_throws ArgumentError residuals(fit; response = "r01", trait = "r01")
            if key == "coef-residual-kernel-include"
                plot = predictive_check(fit; type = :rq_qq, response = ["r01", "r02"],
                                        seed = 59, nsim = 20, ndraws = 20, condition_on_RE = false)
                @test_throws ArgumentError predictive_check(fit; nsim = 20, ndraws = 21)
                expected, _ = read_table("coef-residual-qq-points")
                for panel in plot.panels
                    points = expected[:, 1] .== panel.label
                    @test panel.theoretical ≈ Float64.(expected[points, 2]) atol = 1e-12
                    @test all(isapprox.(panel.sample, Float64.(expected[points, 3]); atol = 2e-6, rtol = 0))
                end
                svg = sprint(show, MIME"image/svg+xml"(), plot)
                masked = count(==("missing_response"), diagnostic_table(plot).status)
                @test masked == 2
                @test occursin("Missing responses omitted: $masked", svg)
                @test occursin("Normal quantile", svg)
                write(joinpath(out, "coef-residual-julia.svg"), svg)
            end
            actual = diagnostic_table(report).residual
            expected = measure.(first(read_table("$key-normal"))[:, 11])
            println(kind, " ", policy, " maximum standardized residual difference=",
                    maximum(abs, skipmissing(actual - expected)))
        end
    end
end

@testset "Wide coefficient residual row positions" begin
    vals, names = read_table("varied-wide-missing")
    cols = Tuple(j == 1 ? Int.(vals[:, j]) : measure.(vals[:, j]) for j in axes(vals, 2))
    wide = NamedTuple{Tuple(Symbol.(vec(names)))}(cols)
    meta = first(readdlm(joinpath(out, "wide-reference-interleaved", "metadata.csv"), ',', String; header = true))
    column_data = (; response = meta[:, 1], pathway = meta[:, 2])
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    formula = :($lhs ~ 0 + pathway + pathway & x + kernel_coef(1 + x | response, K = K, rho = 0.58))
    for policy in ("drop", "include")
        fit = gllvm(formula, wide; column_data, missing = miss_control(response = policy),
                    kernel_env = (; K), kernel_labels = labels)
        check_rows(diagnostic_table(residuals(fit; seed = 59)), "coef-residual-wide-$policy")
    end
end

end
