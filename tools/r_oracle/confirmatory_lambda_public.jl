using LinearAlgebra: diagind
using DelimitedFiles, GLLVModels, Test

const oracle_dir = only(ARGS)
const response_names = string.('a':'e')
const group = ["A", "B", "A", "B", missing]
const axes_by_group = (; A=1, B=2)

function oracle_matrix(stem, axes)
    values, header = readdlm(joinpath(oracle_dir, stem * ".tsv"), '\t', Any; header=true)
    @test first(header) == "response"
    @test String.(values[:, 1]) == response_names
    @test String.(vec(header[2:end])) == axes
    return map(x -> x == "NA" ? NaN : Float64(x), values[:, 2:end])
end

function matches_case(stem, actual, axes=["LV1", "LV2"])
    @test actual isa Matrix{Float64}
    @test isequal(actual, oracle_matrix(stem, axes))
end

@testset "Public confirmatory loading constraints" begin
    default = confirmatory_lambda(response_names, group, 2, axes_by_group)
    matches_case("default", default)
    @test isequal(default, confirmatory_lambda(response_names, group, 2; loads_on=axes_by_group))
    @test all(isnan, default[end, :])

    automatic = confirmatory_lambda(response_names, group, 2, axes_by_group, nothing)
    matches_case("automatic", automatic)
    @test isequal(automatic, confirmatory_lambda(response_names, group, 2;
                                                loads_on=axes_by_group, anchors=:auto))
    matches_case("explicit", confirmatory_lambda(Symbol.(response_names), group, 2,
                                                axes_by_group, [:c, :d], ["alpha", "beta"]),
                 ["alpha", "beta"])
    matches_case("multi_axis", confirmatory_lambda(response_names, group, 3;
                                                 loads_on=(; A=[1, 3], B=2)),
                 ["LV1", "LV2", "LV3"])
    matches_case("numeric_groups", confirmatory_lambda(response_names, [1.0, 2, 1, 2, missing],
                                                       2, [1 => 1, "2" => 2]))
    @test isempty(read(joinpath(oracle_dir, "default-warnings.txt"), String))

    missing_group = @test_logs (:warn, r"absent.*has no matching species") begin
        confirmatory_lambda(response_names, group, 2, (; absent=1, B=2))
    end
    matches_case("unknown_group", missing_group)
    @test occursin("has no matching species", read(joinpath(oracle_dir, "unknown_group-warnings.txt"), String))

    failure = @test_logs (:warn, r"absent.*has no matching species") begin
        try
            confirmatory_lambda(response_names, group, 2, (; absent=1, A=1, B=2), nothing)
        catch err
            err
        end
    end
    @test failure isa ArgumentError
    @test occursin("can anchor axis 1", sprint(showerror, failure))
    @test occursin("can anchor axis", read(joinpath(oracle_dir, "unknown_automatic-error.txt"), String))

    skip_absent = @test_logs (:warn, r"absent.*has no matching species") begin
        confirmatory_lambda(response_names, group, 2, (; absent=1, A=1, B=2), :auto)
    end
    @test isequal(skip_absent, automatic)

    upper = @test_logs (:warn, r"Responses a will have no estimated loading") begin
        confirmatory_lambda(response_names, group, 2, (; A=2, B=1))
    end
    matches_case("upper_free", upper)
    @test occursin("will have no estimated loading", read(joinpath(oracle_dir, "upper_free-warnings.txt"), String))
    pinned_lower = @test_logs confirmatory_lambda(response_names, group, 2, (; A=2, B=1), ["a", missing])
    matches_case("upper_fixed", pinned_lower)
    @test isempty(read(joinpath(oracle_dir, "upper_fixed-warnings.txt"), String))

    for (name, fragment, constructor) in (
        ("upper_pin", "strict upper triangle",
         () -> confirmatory_lambda(response_names, group, 2, axes_by_group, [missing, "a"])),
        ("unknown_anchor", "not in",
         () -> confirmatory_lambda(response_names, group, 2, axes_by_group, ["f", "d"])),
        ("axis_range", "Axis index for group",
         () -> confirmatory_lambda(response_names, group, 2, (; A=3, B=2))),
        ("axis_labels", "must have length",
         () -> confirmatory_lambda(response_names, group, 2, axes_by_group; axis_labels=["alpha"])),
    )
        pinned_message = join(split(read(joinpath(oracle_dir, name * "-error.txt"), String)), " ")
        @test occursin(fragment, pinned_message)
        failure = try
            constructor()
        catch err
            err
        end
        @test failure isa ArgumentError
        @test occursin(fragment, sprint(showerror, failure))
    end
end

@testset "Confirmed loading matrix in ordinary wide and long fits" begin
    raw, header = readdlm(joinpath(oracle_dir, "fit-data.tsv"), '\t', Float64; header=true)
    names = String.(vec(header)[2:end])
    @test names == string.('a':'f')
    columns = Float64.(raw[:, 2:end])
    ids = Int.(raw[:, 1])
    wide = (; unit=ids, a=columns[:, 1], b=columns[:, 2], c=columns[:, 3],
            d=columns[:, 4], e=columns[:, 5], f=columns[:, 6])
    long = (; unit=repeat(ids, length(names)), response=repeat(names; inner=length(ids)),
            value=vec(columns))
    M = confirmatory_lambda(names, repeat(["A", "B"], 3), 2, axes_by_group)
    wide_fit = gllvm(:(responses(a,b,c,d,e,f) ~ 0 + latent(1 | unit, d=2, unique=false)),
                     wide; unit=:unit, lambda_constraint=(unit=M,))
    long_fit = gllvm(:(value ~ 0 + latent(0 + response | unit, d=2, unique=false)),
                     long; unit=:unit, response=:response, lambda_constraint=(unit=M,))
    for (layout, fit) in (("wide", wide_fit), ("long", long_fit))
        @test fit.fit.converged
        @test fit.traits == names
        loadings = fit.fit.pars.Λ
        @test loadings[isfinite.(M)] == M[isfinite.(M)]
        covariance = loadings * loadings'
        covariance[diagind(covariance)] .+= fit.fit.pars.σ_eps^2
        expected = readdlm(joinpath(oracle_dir, "fit-$layout-covariance.tsv"), '\t', Float64)
        @test maximum(abs, covariance - expected) < 1e-4
        expected_ll = parse(Float64, readchomp(joinpath(oracle_dir, "fit-$layout-ll.txt")))
        @test loglikelihood(fit) ≈ expected_ll atol=1e-4 rtol=0
    end
end
