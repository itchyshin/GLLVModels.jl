using DelimitedFiles, GLLVModels, Test
using Distributions: Gamma, Poisson

out = only(ARGS)
@testset "Zero-truncated NB2 fit and prediction scales" begin
    data = readdlm(joinpath(out, "data.csv"), ',', Any; skipstart = 1)
    unit = Int.(data[:, 1])
    response = String.(data[:, 2])
    value = Int.(data[:, 3])
    rows = (; unit, response, value)
    target = readdlm(joinpath(out, "metrics.csv"), ',', Float64; skipstart = 1)
    family = truncated_nbinom2()
    @test family === TruncatedNegBin2()
    @test truncated_nbinom2(link = "log") === family
    @test truncated_nbinom2(:log) === family
    @test_throws ArgumentError truncated_nbinom2(link = "identity")

    Y = permutedims(reshape(value, :, 2))
    counts = (; unit = sort(unique(unit)), a = collect(Y[1, :]), b = collect(Y[2, :]))
    formula = :(responses(a, b) ~ 1)
    wide = gllvm(formula, counts; unit = :unit, family)
    long = gllvm(@formula(value ~ 1), rows; K = 0, response = :response, unit = :unit,
                 family, disp_group = :species)
    @test wide isa TruncatedNegBin2PerTraitFit
    @test wide.converged
    @test wide.β == long.β
    @test wide.r == long.r
    @test wide.β ≈ target[:, 1] atol = 1e-6 rtol = 0
    @test wide.r ≈ target[:, 2] atol = 1e-5 rtol = 0
    @test loglikelihood(wide) ≈ target[1, 3] atol = 1e-6 rtol = 0
    rate = vec(permutedims(predict(wide, Y; type = :response)))
    positive_mean = vec(permutedims(predict(wide, Y; type = :mean)))
    rate_gap = maximum(abs, rate - Float64.(data[:, 4]))
    mean_gap = maximum(abs, positive_mean - Float64.(data[:, 5]))
    @test rate_gap < 1e-6
    @test mean_gap < 1e-6
    @info "Truncated NB2 prediction scales" rate_gap mean_gap
    wald = confint(wide, Y; method = :wald, parm = "beta")
    @test wald.pd_hessian
    @test wald.se ≈ target[:, 4] atol = 2e-5 rtol = 0

    shared = gllvm(formula, counts; unit = :unit, family, disp_group = nothing)
    native = gllvm(@formula(value ~ 1), rows; K = 0, response = :response, unit = :unit,
                   family = TruncatedNegBin2())
    @test native isa TruncatedNegBin2Fit
    @test shared.r == native.r
    @test shared.β == native.β
    @test loglikelihood(wide) > loglikelihood(shared)
    @test_throws ArgumentError gllvm(formula, counts; unit = :unit, family, disp_group = [1, 1])
    invalid = merge(counts, (; a = [0; counts.a[2:end]]))
    @test_throws ArgumentError gllvm(formula, invalid; unit = :unit, family)
    @info "Truncated NB2 rank-zero agreement" coefficient_gap=maximum(abs, wide.β - target[:, 1]) dispersion_gap=maximum(abs, wide.r - target[:, 2]) se_gap=maximum(abs, wald.se - target[:, 4])
end


@testset "Response-specific dispersion spelling" begin
    data = readdlm(joinpath(out, "data.csv"), ',', Any; skipstart = 1)
    unit = Int.(data[:, 1])
    response = String.(data[:, 2])
    value = Int.(data[:, 3])
    rows = (; unit, response, value)
    Y = permutedims(reshape(value, :, 2))
    counts = (; unit = sort(unique(unit)), a = vec(Y[1, :]), b = vec(Y[2, :]))
    wide_formula = :(responses(a, b) ~ 1)
    long_formula = @formula(value ~ 1)
    family = truncated_nbinom2()

    wide_fit(; kwargs...) = gllvm(wide_formula, counts; unit = :unit, family, kwargs...)
    long_fit(; kwargs...) = gllvm(long_formula, rows; K = 0, response = :response,
                                  unit = :unit, family, kwargs...)
    matrix_fit(groups) = gllvm(long_formula, Y, NamedTuple(); K = 0, family,
                              disp_group = groups)
    signature(fit) = (typeof(fit), fit.β, fit.r, loglikelihood(fit), fit.converged)
    for fit in (wide_fit, long_fit)
        @test signature(fit(disp_group = :response)) == signature(fit(disp_group = :species))
        @test signature(fit(disp_group = [2, 1])) == signature(fit(disp_group = :species))
        @test_throws ArgumentError fit(disp_group = [1, 1])
    end
    @test signature(matrix_fit(:response)) == signature(matrix_fit(:species))
    @test signature(wide_fit()) == signature(wide_fit(disp_group = :response))
    @test signature(long_fit()) == signature(long_fit(disp_group = nothing))
    @test signature(long_fit()) == signature(wide_fit(disp_group = nothing))
    @test_throws ArgumentError fit_gllvm(Y; K = 0, family, disp_group = :response)
    @test_throws ArgumentError gllvm(wide_formula, counts; unit = :unit, family = Poisson(),
                                    disp_group = :response)
    @test_throws ArgumentError gllvm(long_formula, Y, NamedTuple(); K = 0, family = Poisson(),
                                    disp_group = :response)

    # The long adapter forwards a nondefault group value after applying the retention policy.
    measured = Vector{Union{Missing,Float64}}(value .+ (unit .% 5) ./ 7)
    measured[3] = missing
    measured[end - 2] = missing
    long_gamma = (; unit, response, value = measured)
    Y_gamma = permutedims(reshape(measured, :, 2))
    wide_gamma = (; unit = counts.unit, a = Y_gamma[1, :], b = Y_gamma[2, :])
    retained = (; family = Gamma(), unit = :unit, keep_data = true,
                 missing = miss_control(response = "include"))
    fit_long_gamma(; kwargs...) = gllvm(long_formula, long_gamma; K = 0, response = :response,
                                         retained..., kwargs...)
    fit_wide_gamma(; kwargs...) = gllvm(wide_formula, wide_gamma; retained..., kwargs...)
    for fit in (fit_long_gamma, fit_wide_gamma)
        modern = fit(disp_group = :response)
        legacy = fit(disp_group = :species)
        @test modern.fit.converged
        @test modern.fit.α == legacy.fit.α
        @test length(modern.fit.α) == 2
        @test loglikelihood(modern) == loglikelihood(legacy)
        @test nobs(modern) == length(value) - 2
        @test isequal(predict_missing(modern), predict_missing(legacy))
        @test length(fit().fit.α) == 1
    end
end
