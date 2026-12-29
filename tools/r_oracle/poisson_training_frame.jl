using DelimitedFiles, GLLVModels, Test
using Distributions: Poisson
import StatsModels
using StatsModels: coefnames, modelmatrix, nobs

function read_frame(root, name)
    values, names = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return values, Tuple(Symbol.(vec(names)))
end

count_or_missing(x) = x == "NA" ? missing : Int(x)

@testset "Retained Poisson fitted training rows and terms" begin
    root = only(ARGS)
    raw_wide, _ = read_frame(root, "wide")
    raw_long, _ = read_frame(root, "long")
    wide = (unit = Int.(raw_wide[:, 1]), a = count_or_missing.(raw_wide[:, 2]),
            b = count_or_missing.(raw_wide[:, 3]), c = count_or_missing.(raw_wide[:, 4]))
    long = (unit = Int.(raw_long[:, 1]), response = String.(raw_long[:, 2]),
            count = count_or_missing.(raw_long[:, 3]))
    @test !issorted(wide.unit)
    @test count(ismissing, long.count) == 5
    @test count(isequal(0), long.count) == 82
    formula = :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false))
    for layout in ("wide", "long"), policy in ("include", "drop")
        missing_policy = miss_control(response = policy)
        fit = if layout == "wide"
            gllvm(formula, wide; unit = :unit, family = Poisson(), missing = missing_policy)
        else
            gllvm(@formula(count ~ 1), long; response = :response, unit = :unit,
                  family = Poisson(), K = 1, keep_data = true, missing = missing_policy)
        end

        prefix = "$layout-$policy"
        expected_frame, frame_names = read_frame(root, "$prefix-frame")
        expected_design, matrix_names = read_frame(root, "$prefix-matrix")
        expected_fit, _ = read_frame(root, "$prefix-fit")
        expected_terms = readlines(joinpath(root, "$prefix-terms.txt"))
        expected_labels = layout == "wide" ? ["c", "b", "a"] : ["a", "b", "c"]
        frame = modelframe(fit)
        r_frame = modelframe(fit; format = :r_table)
        design = modelmatrix(fit)
        r_terms = terms(fit; format = :r_table)
        @test fit.fit.converged && expected_fit[1, 3] == "converged"
        @test loglikelihood(fit) ≈ expected_fit[1, 1] atol=2e-6 rtol=0
        @test nobs(fit) == expected_fit[1, 2] == length(first(frame)) == size(design, 1)
        @test keys(frame) == (layout == "wide" ? (:value, :response) : (:count, :response))
        @test keys(r_frame) == frame_names
        @test first(frame) == first(r_frame) == Int.(expected_frame[:, 1])
        @test string.(frame.response) == string.(last(r_frame)) == String.(expected_frame[:, 2])
        @test count(isequal(0), first(frame)) == 82
        @test design == Float64.(expected_design)
        @test coefnames(fit) == expected_labels
        @test collect(string.(matrix_names)) == string.(frame_names[2], expected_labels)
        @test design * coef(fit) == [coef(fit)[findfirst(==(string(label)), expected_labels)]
                                    for label in frame.response]
        @test keys(frame) == Tuple(StatsModels.termvars(terms(fit)))
        @test string.(StatsModels.termvars(r_terms)) == expected_terms[1:2]
        @test StatsModels.omitsintercept(r_terms) && expected_terms[3] == "0"
        @test_throws ArgumentError modelframe(fit; format = :invalid)
        @test_throws ArgumentError terms(fit; format = :invalid)
        first(frame)[1] = -1
        frame.response[1] = first(label for label in frame.response if label != frame.response[1])
        design[1, :] .= -1
        @test first(modelframe(fit))[1] == expected_frame[1, 1]
        @test string(modelframe(fit).response[1]) == expected_frame[1, 2]
        @test modelmatrix(fit)[1, :] == expected_design[1, :]
    end

    ordinary = gllvm(formula, (
        unit = wide.unit, a = coalesce.(wide.a, 0),
        b = coalesce.(wide.b, 0), c = coalesce.(wide.c, 0),
    ); unit = :unit, family = Poisson())
    retained_wide = gllvm(formula, wide; unit = :unit, family = Poisson(), keep_data = true)
    @test length(modelframe(retained_wide).value) == 355
    @test size(modelmatrix(retained_wide)) == (355, 3)
    @test ordinary isa GLLVModels.PoissonFit
    @test_throws MethodError modelframe(ordinary)
    @test_throws MethodError modelmatrix(ordinary)
    @test_throws MethodError terms(ordinary)
end
