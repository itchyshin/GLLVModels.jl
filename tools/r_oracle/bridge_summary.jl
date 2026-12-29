# Compare ordinary Julia reports with the live R oracle in bridge_summary.R.
using DelimitedFiles, GLLVModels, Test

source, reference = ARGS

function report_rows(path)
    values, header = readdlm(path, '\t', Any; header = true)
    return values, vec(String.(header))
end

function compare_tokens(actual, expected)
    a, b = split(strip(actual)), split(strip(expected))
    length(a) == length(b) || return false
    return all(zip(a,b)) do (left,right)
        x, y = tryparse(Float64, left), tryparse(Float64, right)
        x === nothing || y === nothing ? left == right : x == y
    end
end

@testset "Ordinary summary and tidy versus the pinned R Julia engine" begin
    for tag in ("gaussian", "poisson", "poisson-masked")
        @testset "$tag" begin
            payload(field) = readdlm(joinpath(source, "$tag-payload-$field.tsv"), '\t')
            ref(field) = report_rows(joinpath(reference, "$tag-$field.tsv"))
            y = payload("y")
            unit = vec(payload("units"))
            labels = string.(vec(payload("labels")))
            data = (; unit, r3 = y[1,:], r1 = y[2,:], r4 = y[3,:], r2 = y[4,:])
            form = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
            mask = tag == "poisson-masked" ? Bool.(payload("mask")) : nothing
            rule = :gllvmtmb_julia
            if tag == "gaussian"
                fit = gllvm(form, data; unit = :unit)
                @test summary(fit) isa GLLVModels.GllvmSummary
                @test !isempty(tidy(fit; conf_int = true))
                report = summary(fit; rule)
                tidy_call = (; kwargs...) -> tidy(fit; rule, kwargs...)
            else
                fit = if mask === nothing
                    gllvm(form, data; unit = :unit, family = GLLVModels.Poisson())
                else
                    gllvm(@formula(value ~ 1), y, (;); K = 1, family = GLLVModels.Poisson(), mask)
                end
                @test summary(fit) isa String
                report = summary(fit, y; rule, response_names = labels, mask)
                if mask !== nothing
                    missing_y = ifelse.(mask, y, missing)
                    alternate = summary(fit, missing_y; rule, response_names = labels)
                    @test alternate.header == report.header
                    @test alternate.covariance.Sigma == report.covariance.Sigma
                end
                tidy_call = (; kwargs...) -> tidy(fit; rule, response_names = labels, kwargs...)
            end
            rows, header = ref("header")
            @test keys(report.header) == Tuple(Symbol.(header))
            for (i, name) in enumerate(keys(report.header))
                value = getproperty(report.header, name)
                if value isa Bool
                    @test uppercase(string(value)) == rows[1, i]
                elseif value isa AbstractFloat
                    @test value ≈ rows[1, i] atol=1e-7 rtol=0
                elseif value isa AbstractVector
                    @test value == rows[:, i]
                else
                    @test value == rows[1, i]
                end
            end
            statuses, _ = ref("status")
            @test String.(collect(keys(report.status))) == statuses[:, 1]
            @test report.status.partial
            @test report.status.note == statuses[2, 2]
            @test all(isnothing, values(report.status)[3:end])
            @test all(==("NA"), statuses[3:end,2])
            for (field, matrix) in (
                ("loadings", report.coefficients.loadings),
                ("Sigma", report.covariance.Sigma),
                ("correlation", report.covariance.correlation),
            )
                rows, _ = ref(field)
                @test rows[:, 1] == repeat(matrix.rownames; outer = size(matrix, 2))
                @test rows[:, 2] == repeat(collect(matrix.colnames); inner = size(matrix, 1))
                @test maximum(abs, vec(Matrix(matrix)) - Float64.(rows[:, 3])) < 1e-7
            end
            rows, _ = ref("communality")
            @test report.covariance.communality.names == rows[:, 1]
            @test maximum(abs, collect(report.covariance.communality) - Float64.(rows[:, 2])) < 1e-7
            for effects in (:fixed, :ran_pars, :cutpoint)
                table = tidy_call(; effects = String(effects))
                expected, columns = ref("tidy-$effects")
                @test keys(table) == Tuple(Symbol.(columns))
                @test table.term == expected[:,1]
                @test maximum(abs, table.estimate - Float64.(expected[:,2]); init = 0.0) < 1e-7
                if effects === :fixed
                    @test all(isnan, table.var"std.error")
                    @test all(==("NA"), expected[:,3])
                    @test table.inference_status == expected[:,4]
                end
            end
            @test_throws ArgumentError tidy_call(conf_int = true)
            @test_throws ArgumentError tidy_call(effects = :unknown)
            for digits in (2, 3)
                expected = read(joinpath(reference, "$tag-print-$digits.txt"), String)
                actual = sprint(show, report; context = :compact => false)
                digits == 2 && (actual = sprint(io -> show(io, report; digits)))
                @test compare_tokens(actual, expected)
            end
        end
    end
end
