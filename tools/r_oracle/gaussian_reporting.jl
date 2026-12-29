using DelimitedFiles, GLLVModels, Test

input, out = ARGS
values = readdlm(input, ',', Float64; skipstart = 1)
data = (; id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4])
fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), data; unit = :id)
@testset "Gaussian fixed-effect reports versus pinned R" begin
    Y, X = fit.responses, fit.design
    rows = tidy(fit; effects = "fixed", conf_int = true, conf_level = 0.9)
    @test rows == tidy(fit.fit, Y; X, effects = :fixed, conf_int = true, conf_level = 0.9)
    ref, header = readdlm(joinpath(out, "fixed.csv"), ',', Any; header = true)
    columns = Dict(name => i for (i, name) in enumerate(vec(header)))
    @test length(rows) == size(ref, 1) == length(fit.traits)
    @test all(row -> row.link === :identity && row.effect === :fixed, rows)
    for (property, label) in ((:estimate, "estimate"), (:std_error, "std.error"),
                              (:conf_low, "conf.low"), (:conf_high, "conf.high"))
        gap = maximum(abs, getproperty.(rows, property) - Float64.(ref[:, columns[label]]))
        @test gap < 1e-4
        @info "Gaussian fixed-effect report comparison" property gap
    end
    native_default = tidy(fit.fit, Y; X)
    @test all(row -> isnan(row.conf_low) && isnan(row.conf_high), native_default)
    @test getproperty.(native_default, :term) == getproperty.(rows, :term)
    @test_throws ArgumentError tidy(fit.fit, Y; X, conf_level = 1.0)

    report = summary(fit)
    explicit = summary(fit.fit, Y; X)
    @test report.fixef == explicit.fixef
    @test summary(fit.fit) isa String
    @test_throws ArgumentError tidy(fit.fit)
    @test_throws ArgumentError summary(fit.fit; report = true)
    ref = readdlm(joinpath(out, "header.csv"), ',', Any; skipstart = 1)
    @test report.p == ref[1, 1]
    @test report.estimator === :ML
    @test report.converged && ref[1, 3] in ("TRUE", true)
    @test report.logLik ≈ Float64(ref[1, 2]) atol = 1e-5 rtol = 0
    @test report.se_status === :ok
    @test getproperty.(report.fixef, :estimate) == getproperty.(rows, :estimate)
    @test getproperty.(report.fixef, :std_error) == getproperty.(rows, :std_error)
end

@testset "Reports on retained long data" begin
    n = length(data.id)
    long = (; unit = repeat(data.id, 3), response = repeat(["a", "b", "c"]; inner = n),
            value = vcat(data.a, data.b, data.c))
    stored = gllvm(@formula(value ~ 1), long; K = 1, keep_data = true,
                   response = :response, unit = :unit)
    rows = tidy(stored)
    ref = tidy(fit)
    @test getproperty.(rows, :estimate) ≈ getproperty.(ref, :estimate)
    @test getproperty.(rows, :std_error) ≈ getproperty.(ref, :std_error)
    @test summary(stored) isa String
    @test summary(stored; report = true).logLik ≈ summary(fit).logLik

    masked_values = Union{Missing,Float64}[x for x in long.value]
    masked_values[4] = missing
    masked = gllvm(@formula(value ~ 1), merge(long, (; value = masked_values));
                   K = 1, keep_data = true, response = :response, unit = :unit)
    @test all(isfinite, getproperty.(tidy(masked), :std_error))
    @test summary(masked; report = true).se_status === :ok
end
