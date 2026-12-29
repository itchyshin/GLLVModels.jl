using DelimitedFiles, GLLVModels, StatsModels, Test

function imputation_fixture(directory)
    raw = readdlm(joinpath(directory, "input.tsv"), '\t'; skipstart = 1)
    x = map(v -> v == "NA" ? missing : Float64(v), raw[:, 2])
    wide = (unit = Int.(raw[:, 1]), x = x, a = Float64.(raw[:, 3]), b = Float64.(raw[:, 4]))
    order = [5:length(wide.unit); 1:4]
    unit = repeat(wide.unit[order]; inner = 2)
    response = repeat(["a", "b"], length(order))
    value = [getproperty(wide, Symbol(label))[i] for (i, label) in zip(unit, response)]
    long = (; unit, response, value, x = wide.x[unit])
    masked_value = Union{Missing,Float64}[value...]
    masked_value[(unit .== 2) .| ((unit .== 18) .& (response .== "a"))] .= missing
    return wide, long, merge(long, (; value = masked_value))
end

function check_imputation_report(fit, directory, tag)
    @test fit.fit.converged
    read_fixture(suffix) = readdlm(joinpath(directory, tag * suffix * ".tsv"), '\t'; header = true)
    likelihood, _ = read_fixture("-fit")
    @test loglikelihood(fit) ≈ only(likelihood) atol=1e-7 rtol=0
    for (suffix, report) in (("-all", imputed(fit; variable = "x", rows = "all")),
                             ("-missing", imputed(fit)),
                             ("-without-se", imputed(fit; se = false)))
        reference, header = read_fixture(suffix)
        @test collect(keys(report)) == Symbol.(vec(header))
        for (j, (field, values)) in enumerate(pairs(report))
            target = reference[:, j]
            if field === :estimate
                @test maximum(abs, values .- Float64.(target)) < 3e-6
            elseif field === :std_error
                unavailable = target .== "NA"
                @test isnan.(values) == unavailable
                @test all(isapprox.(values[.!unavailable], Float64.(target[.!unavailable]); atol=1e-6, rtol=0))
            elseif field === :observed
                @test values == (uppercase.(string.(target)) .== "TRUE")
            elseif field === :level_id
                @test values == string.(target)
            else
                @test values == target
            end
        end
    end
end

@testset "Gaussian predictor imputation with ordinary gllvm and imputed" begin
    @test !isempty(ARGS)
    wide, long, masked = imputation_fixture(first(ARGS))
    policy = miss_control(predictor = "model")
    impute = @formula(x ~ 1)
    wide_fit = gllvm(:(responses(a, b) ~ 1 + mi(x)), wide; unit = :unit,
                     impute, missing = policy)
    long_fit = gllvm(:(value ~ 0 + response + mi(x)), long; response = :response, unit = :unit,
                     impute, missing = policy)
    skipped = gllvm(:(responses(a, b) ~ 1 + mi(x)), wide; impute, missing = policy, se = false)
    order = [5:length(wide.unit); 1:4]
    shuffled = gllvm(:(responses(a, b) ~ 1 + mi(x)), map(col -> col[order], wide);
                     impute, missing = policy)
    dropped = gllvm(:(value ~ 0 + response + mi(x)), masked; impute, missing = policy)
    included = gllvm(:(value ~ 0 + response + mi(x)), masked; impute,
                     missing = miss_control(response = "include", predictor = "model"))
    for directory in ARGS, (tag, fit) in (("wide", wide_fit), ("wide-skip", skipped),
                                         ("wide-shuffled", shuffled), ("long-complete", long_fit), ("long-drop", dropped),
                                         ("long-include", included))
        check_imputation_report(fit, directory, tag)
    end
    @test loglikelihood(wide_fit) == loglikelihood(long_fit)
    @test imputed(wide_fit) == imputed(long_fit) == imputed(shuffled)
    @test imputed(wide_fit).level_id == ["5", "18", "38", "60"]
    @test "2" ∉ imputed(dropped; rows = "all").level_id
    @test "2" in imputed(included; rows = "all").level_id
    @test_throws ArgumentError imputed(wide_fit; variable = "unknown")
    @test_throws ArgumentError imputed(wide_fit; rows = "observed")
    @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1 + mi(x)), wide; impute)
    @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1 + mi(x)), wide;
                                    impute = @formula(a ~ 1), missing = policy)
    repeated = merge(long, map(col -> [col; first(col)], long))
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + mi(x)), repeated;
                                    impute, missing = policy)
    y = permutedims(hcat(wide.a, wide.b))
    native = imputed(wide_fit.fit, wide.x; y)
    @test all(imputed(wide_fit).std_error .> native.std_error[ismissing.(wide.x)])
end
