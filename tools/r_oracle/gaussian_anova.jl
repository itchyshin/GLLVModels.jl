using DelimitedFiles, GLLVModels, Test

input, out = ARGS
values = readdlm(input, ',', Float64; skipstart = 1)
data = (; id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4])
fit1 = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), data; unit = :id)
fit2 = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = false)), data; unit = :id)
@testset "Native Gaussian rank-step comparison versus pinned R" begin
    ref = readdlm(joinpath(out, "anova.csv"), ',', Any; skipstart = 1)
    table = anova(fit2, fit1)
    original = gllvm_anova(fit2.fit, fit1.fit)
    @test isequal(table.LRT, original.LRT)
    @test isequal(table.pvalue, original.pvalue)
    chisq = anova(fit2, fit1; test = "chisq")
    none = anova(fit2, fit1; test = :none)
    @test table.d == Int.(ref[:, 1])
    @test table.npar == Int.(ref[:, 2])
    @test table.loglik ≈ Float64.(ref[:, 3]) atol = 1e-5 rtol = 0
    @test table.df[2] == Int(ref[2, 4])
    @test table.LRT[2] ≈ Float64(ref[2, 5]) atol = 2e-5 rtol = 0
    @test table.test[2] == "chibar (q=2)"
    @test table.pvalue[2] ≈ Float64(ref[2, 6]) atol = 1e-6 rtol = 0
    @test chisq.test[2] == "chisq (requested)"
    @test chisq.pvalue[2] ≈ Float64(ref[2, 7]) atol = 1e-6 rtol = 0
    @test none.test[2] == "none"
    @test ismissing(none.pvalue[2])
    @test occursin("APPROXIMATION", table.note[2])
    @test_throws ArgumentError gllvm_anova(fit1.fit, fit1.fit)
end
@testset "Chi-bar-square mixture values from pinned R" begin
    grid = readdlm(joinpath(out, "mixture.csv"), ',', Float64; skipstart = 1)
    for (lrt, q, expected) in eachrow(grid)
        @test chibar2_pvalue(lrt, Int(q)) ≈ expected atol = 1e-14 rtol = 1e-13
    end
end

@testset "Long Gaussian design and data checks for ANOVA" begin
    n = length(data.id)
    long = (; unit = repeat(data.id, 3), response = repeat(["a", "b", "c"]; inner = n),
            value = vcat(data.a, data.b, data.c), x = repeat(sin.(data.id ./ 4), 3),
            z = repeat(cos.(data.id ./ 7), 3), w = repeat(sin.(data.id ./ 11), 3))
    options = (; keep_data = true, response = :response, unit = :unit)
    base = gllvm(@formula(value ~ 1), long; K = 1, options...)
    added = gllvm(@formula(value ~ 1 + x), long; K = 1, options...)
    compound = gllvm(@formula(value ~ 1 + x), long; K = 2, options...)
    other = gllvm(@formula(value ~ 1 + z + w), long; K = 1, options...)
    table = anova(added, base)
    expected = vec(readdlm(joinpath(out, "anova-fixed.csv"), ',', Float64; skipstart = 1))
    @test table.test[2] == "chisq"
    @test table.df[2] == Int(expected[1])
    @test table.LRT[2] ≈ expected[2] atol = 1e-5 rtol = 0
    @test table.pvalue[2] ≈ expected[3] atol = 1e-5 rtol = 0
    @test anova(compound, base).test[2] == "refused"
    @test ismissing(anova(compound, base).pvalue[2])
    @test_throws ArgumentError anova(added, other)
    @test_throws ArgumentError anova(fit1)
    @test_throws ArgumentError anova(base, base)
    @test_throws ArgumentError anova(fit1.fit, fit2.fit)

    altered = copy(long.value)
    altered[1] += 0.3
    different = gllvm(@formula(value ~ 1 + x), merge(long, (; value = altered)); K = 1, options...)
    @test_throws ArgumentError anova(base, different)
    changed_units = gllvm(@formula(value ~ 1 + x), merge(long, (; unit = long.unit .+ 100));
                         K = 1, options...)
    @test_throws ArgumentError anova(base, changed_units)
    @test anova(fit1, added).test[2] == "chisq"

    no_latent = gllvm(@formula(value ~ 1), long; K = 0, options...)
    first_latent = anova(no_latent, base)
    lrt = only(readdlm(joinpath(out, "anova-first-latent.csv"), ',', Float64; skipstart = 1))
    @test first_latent.test[2] == "refused"
    @test ismissing(first_latent.pvalue[2])
    @test first_latent.LRT[2] ≈ lrt atol = 1e-5 rtol = 0
end

@testset "Masked Gaussian ANOVA against pinned R" begin
    aa = Union{Missing,Float64}[x for x in data.a]
    aa[3] = missing
    masked = merge(data, (; a = aa))
    low = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), masked; unit = :id)
    high = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = false)), masked; unit = :id)
    expected = vec(readdlm(joinpath(out, "anova-masked.csv"), ',', Float64; skipstart = 1))
    table = anova(low, high)
    @test table.test[2] == "chibar (q=2)"
    @test table.LRT[2] ≈ expected[1] atol = 1e-5 rtol = 0
    @test table.pvalue[2] ≈ expected[2] atol = 1e-6 rtol = 0
    bb = copy(aa)
    bb[3], bb[4] = data.a[3], missing
    other = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = false)),
                  merge(data, (; a = bb)); unit = :id)
    @test nobs(low) == nobs(other)
    @test_throws ArgumentError anova(low, other)
end
