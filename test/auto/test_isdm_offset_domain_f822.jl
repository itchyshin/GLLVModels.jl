using GLLVModels, Test, Random, Distributions

# offset(log(x)) on the integrated (iSDM) door with a value outside the function's domain.
# Julia's log / sqrt / ^ throw a DomainError that names neither the offset nor the row, so
# isdm_table, fit_isdm_gllvm and predict(newdata) ended in a raw DomainError. gllvmTMB
# evaluates the entry to NaN and reports "offset has non-finite value(s)". The entry is NaN
# here too: the fit reports it through the existing non-finite check, with the row.
@testset "iSDM offset(): a value outside the function's domain (f8-22)" begin
    G = GLLVModels
    Random.seed!(4)
    nc = 12
    cell = repeat(["c$i" for i in 1:nc], 4)
    trait = repeat(repeat(["sp1", "sp2"], inner = nc), 2)
    src = repeat(["gbif", "survey"], inner = 2nc)
    value = vcat(Float64.(rand(0:5, 2nc)), Float64.(rand(0:1, 2nc)))
    support = 1.0 .+ rand(4nc)
    dat = (cell_id = cell, trait = trait, isdm_source = src, isdm_gbif = Float64.(src .== "gbif"),
           support = support, log_support = log.(support), value = value)
    fam = isdm_sources(gbif = Poisson(), survey = (Binomial(), CLogLogLink()))
    form(off) = :(value ~ 0 + trait + trait & isdm_gbif + offset($off) +
                  latent(0 + trait | cell_id, d = 1, unique = FALSE))
    neg = merge(dat, (support = [i == 3 ? -1.0 : v for (i, v) in enumerate(support)],))
    msg(g) = try
        g(); "(no error thrown)"
    catch e
        e isa ArgumentError ? e.msg : sprint(showerror, e)
    end

    @testset "fit and table: the non-finite-offset error, with the row" begin
        for off in (:(log(support)), :(sqrt(support)), :(support ^ 0.5), :(log(support) + 1))
            @test_throws ArgumentError isdm_table(form(off), neg; family = fam)
            @test_throws ArgumentError fit_isdm_gllvm(form(off), neg; family = fam)
            @test startswith(msg(() -> isdm_table(form(off), neg; family = fam)),
                             "`offset()` has 1 non-finite value(s). First at row 3.")
        end
    end

    fit = fit_isdm_gllvm(form(:(log(support))), dat; family = fam)

    @testset "predict(newdata): NaN on that row, the other rows untouched" begin
        base = predict(fit; newdata = dat).est
        r = predict(fit; newdata = neg).est
        @test isnan(r[3])
        @test r[setdiff(1:end, 3)] == base[setdiff(1:end, 3)]
        @test isnan(predict(fit; newdata = neg, type = :response).est[3])
        # the same row with NaN in the column already gave NaN
        nanrow = merge(dat, (support = [i == 3 ? NaN : v for (i, v) in enumerate(support)],))
        @test isnan(predict(fit; newdata = nanrow).est[3])
    end

    @testset "values inside the domain: unchanged" begin
        fit_col = fit_isdm_gllvm(form(:log_support), dat; family = fam)
        @test fit.loglik ≈ fit_col.loglik atol = 1e-10
        @test fit.table.offset == log.(support)
        @test predict(fit; newdata = dat).est ≈ fit.eta atol = 1e-10
        # An error that is not a domain error is not swallowed: these go THROUGH the wrapper
        # (`log` with three arguments is a MethodError), so they fail if it catches everything.
        @test_throws MethodError isdm_table(form(:(log(support, support, support))), dat; family = fam)
        @test_throws ErrorException G._isdm_nan_outside_domain(_ -> error("other"))(1.0)
        @test isnan(G._isdm_nan_outside_domain(log)(-1.0))
    end
end
