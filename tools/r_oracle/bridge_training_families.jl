using DelimitedFiles, GLLVModels, Test
using GLLVModels: Beta, Binomial, ProbitLink, CLogLogLink
const GL = GLLVModels

root, runtime = ARGS
policy = miss_control(response = "include")
fixtures = joinpath(runtime, "response-kernel-coefficients")
float_or_missing(x) = x == "NA" ? missing : Float64(x)
int_or_missing(x) = x == "NA" ? missing : Int(x)

function check_accessors(fit, y, measured, tag, reference)
    rows = reference[reference[:, 1] .== tag, :]
    @test size(rows) == (3, 4)
    @test rows[:, 3] == ["model.frame", "model.matrix", "terms"]
    @test all(==("gllvmTMB_training_frame_unavailable"), rows[:, 4])
    @test nobs(fit, y; mask = measured) == first(rows[:, 2])
    @test isfinite(loglikelihood(fit))
    for accessor in (modelframe, modelmatrix, terms)
        @test_throws MethodError accessor(fit)
        @test_throws r"stores no formula or training data" accessor(fit; rule = :gllvmtmb_julia)
    end
end

@testset "Additional JuliaCall training-design families" begin
    @test read(joinpath(root, "pin.tsv")) == read(joinpath(root, "naming.tsv"))
    @test read(joinpath(root, "pin-ordinal.tsv")) == read(joinpath(root, "naming-ordinal.tsv"))
    reference, _ = readdlm(joinpath(root, "pin.tsv"), '\t', Any; header = true)

    beta = readdlm(joinpath(fixtures, "bridge-beta/pin/beta-masked-input.tsv"), '\t', Any)
    a, b, c, d = eachcol(map(float_or_missing, beta[:, 2:5]))
    Y = permutedims(hcat(a, b, c, d))
    data = (; unit = String.(beta[:, 1]), a, b, c, d)
    wide = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
    fit = gllvm(wide, data; unit = :unit, family = Beta(), missing = policy)
    @test fit isa GL.BetaGroupedFit
    check_accessors(fit, Y, .!ismissing.(Y), "beta", reference)

    ordinal, _ = readdlm(joinpath(root, "pin-ordinal.tsv"), '\t', Any; header = true)
    Y = permutedims(map(int_or_missing, ordinal[:, 2:5]))
    units = String.(ordinal[:, 1])
    long = (; unit = repeat(units; inner = 4),
             response = repeat(["a", "b", "c", "d"], length(units)), value = vec(Y))
    for (tag, family) in (("ordinal", ordinal_logit()), ("ordinal_probit", ordinal_probit()))
        fit = gllvm(@formula(value ~ 1), long; response = :response, unit = :unit, K = 1, family)
        @test fit isa GL.OrdinalPerTraitFit
        check_accessors(fit, Y, .!ismissing.(Y), tag, reference)
    end

    counts = readdlm(joinpath(fixtures, "bridge-binomial-masked/pin/input.tsv"), '\t', Any)
    trials = readdlm(joinpath(fixtures, "bridge-binomial-masked/candidate/probit-trials.tsv"),
                     '\t', Int)
    measured = Bool.(readdlm(joinpath(fixtures, "bridge-binomial-masked/pin/mask.tsv"), '\t', Int))
    Y = permutedims(map(int_or_missing, counts[:, [2, 4, 5, 6]]))
    Y[.!measured] .= missing
    for (tag, link) in (("binomial_probit", ProbitLink()), ("binomial_cloglog", CLogLogLink()))
        fit = gllvm(@formula(value ~ 1), Y, (; unit = String.(counts[:, 1]));
                    K = 1, family = Binomial(), N = trials, link)
        @test fit isa GL.BinomialFit
        check_accessors(fit, Y, measured, tag, reference)
    end
end

@testset "Mixed Gaussian, Poisson and binomial bridge training design" begin
    for file in ("mixed.tsv", "mixed-data.tsv")
        @test read(joinpath(root, "pin-" * file)) == read(joinpath(root, "naming-" * file))
    end
    reference, _ = readdlm(joinpath(root, "pin-mixed.tsv"), '\t', Any; header = true)
    input, _ = readdlm(joinpath(root, "pin-mixed-data.tsv"), '\t', Any; header = true)
    units = String.(input[:, 1])
    Y = permutedims(Float64.(input[:, 2:4]))
    long = (; unit = repeat(units; inner = 3),
             response = repeat(["a", "b", "c"], length(units)), value = vec(Y))
    family = [GL.Normal(), GL.Poisson(), Binomial()]
    matrix_fit = gllvm(@formula(value ~ 1), Y, (; unit = units); K = 1, family)
    long_fit = gllvm(@formula(value ~ 1), long; response = :response, unit = :unit, K = 1, family)
    for (fit, layout) in ((matrix_fit, "wide"), (long_fit, "long"))
        @test fit isa GL.MixedFamilyFit
        check_accessors(fit, Y, trues(size(Y)), layout, reference)
    end
end
