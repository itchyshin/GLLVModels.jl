using DelimitedFiles, GLLVModels, Test

const GL = GLLVModels

function check_rows(report, root, label; atol=2e-5)
    expected, header = readdlm(joinpath(root, label * "-rows.tsv"), '\t', Any; header=true)
    names = Tuple(Symbol.(vec(header)))
    @test propertynames(first(report)) == names
    @test length(report) == size(expected, 1)
    for (j, column) in enumerate(names)
        raw = expected[:, j]
        actual = getproperty.(report, column)
        if column in (:estimate, :correlation, :lower, :upper)
            valid = raw .!= "NA"
            @test ismissing.(actual) == .!valid
            @test all(i -> isapprox(actual[i], Float64(raw[i]); atol, rtol=0), findall(valid))
        elseif column == :diagonal
            @test actual == (raw .== "TRUE")
        else
            @test actual == raw
        end
    end
end

function check_display(report, root, label)
    oracle = split.(strip.(readlines(joinpath(root, label * "-print.txt"))))
    shown = sprint(show, MIME"text/plain"(), report)
    fields = split.(strip.(split(shown, '\n')))
    @test fields[1] == oracle[1]
    @test length(fields) == length(oracle)
    @test !occursin("validation_row", shown)
    @test string(report) == shown
    io = IOBuffer()
    @test print(io, report) === nothing
    @test String(take!(io)) == shown
    @test isequal(collect(GL.Tables.rows(report)), collect(report))
    numeric = findall(name -> name in ("estimate", "correlation"), fields[1])
    for (row, expected) in zip(fields[2:end], oracle[2:end])
        @test length(row) == length(expected)
        for j in eachindex(row)
            if j in numeric
                @test parse(Float64, row[j]) ≈ parse(Float64, expected[j]) atol=2e-5 rtol=0
            else
                @test row[j] == expected[j]
            end
        end
    end
end

@testset "Pinned reportable covariance and correlation display" begin
    input, root = ARGS
    raw, _ = readdlm(input, ',', Float64; header=true)
    wide = (; unit=Int.(raw[:, 1]), a=raw[:, 2], b=raw[:, 3], c=raw[:, 4])
    long = (; unit=repeat(wide.unit; inner=3),
              response=repeat(["a", "b", "c"], length(wide.unit)),
              value=vec(permutedims(hcat(wide.a, wide.b, wide.c))))
    wide_fit = gllvm(
        :(responses(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=false)), wide; unit=:unit
    )
    long_fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response, K=1, keep_data=true)
    @test wide_fit.fit.converged
    @test long_fit.converged
    @test loglikelihood(wide_fit) ≈ loglikelihood(long_fit) atol=1e-7 rtol=0

    for (layout, fit) in (("wide", wide_fit), ("long", long_fit))
        for measure in (:covariance, :correlation)
            report = extract_Sigma_table(fit; format=:report, measure, entries=:offdiag)
            label = "$layout-$measure"
            check_rows(report, root, label)
            check_display(report, root, label)
            @test all(row -> !isempty(row.validation_row), report)
            @test all(row -> !occursin(row.validation_row, string(report)), report)
        end
    end

    rows = extract_Sigma_table(wide_fit; entries=:offdiag)
    @test rows isa Vector
    @test isequal(rows, collect(extract_Sigma_table(wide_fit; format=:report, entries=:offdiag)))
    @test propertynames(first(extract_Sigma_table(long_fit))) == (:trait_i, :trait_j, :value)
    @test extract_Sigma_table(long_fit; part=:shared) ==
        invoke(extract_Sigma_table, Tuple{GL._GllvmOrTwoLevel}, long_fit; part=:shared)
    @test_throws ArgumentError extract_Sigma_table(long_fit; part=:unique)
    @test_throws ArgumentError extract_Sigma_table(wide_fit.fit; format=:report)

    for (layout, fit, labels) in (
        ("wide", wide_fit, nothing),
        ("long", gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
            grouping=[GroupingTerm(:unit; mode=:latent, rank=1, unique=false)]), ["a","b","c"]),
    )
        options = (; tier=:unit, entries=:offdiag, response_names=labels)
        corr = extract_correlations(fit; format=:report, options...)
        label = "$layout-correlations"
        check_rows(corr, root, label)
        check_display(corr, root, label)
        @test isequal(collect(corr), extract_correlations(fit; format=:r_table, options...))
        @test !hasproperty(first(corr), :validation_row)
    end
    @test extract_correlations(wide_fit) ≈ extract_Sigma(wide_fit).R

    zero = GL._ReportableCovarianceTable(rows[1:0])
    @test isempty(zero)
    @test split(string(zero)) == String.(filter(!=(:validation_row), collect(propertynames(first(rows)))))
    @test_throws ArgumentError extract_Sigma_table(wide_fit; format=:unsupported)
    @test_throws ArgumentError extract_correlations(wide_fit; format=:unsupported)
end
