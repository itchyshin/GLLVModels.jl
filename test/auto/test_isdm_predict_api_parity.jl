module TestIsdmPredictApiParity

using Test, GLLVModels, Distributions, Random

include(joinpath(@__DIR__, "..", "fixtures", "isdm", "isdm_fixture_io.jl"))

@testset "iSDM prediction API parity" begin
    case = isdm_case("predict")
    data = read_isdm_csv(case.csv)
    fit = fit_isdm_gllvm(case.formula, data; family = case.family)
    @test fit isa IsdmFit
    conditional = predict(fit)
    fixed = predict(fit; re_form = :zero)
    @test conditional.est == fit.eta
    @test fixed.est == fit.table.X * fit.b_fix .+ fit.table.offset
    @test conditional.est != fixed.est
    @test fitted(fit) == predict(fit; type = :response)

    rows = randperm(Random.Xoshiro(1226), length(data.value))[1:12]
    subset = map(col -> col[rows], data)
    full_forms = (:all, "all", "~.", Expr(:call, :~, Symbol(".")))
    zero_forms = (:zero, "zero", "~0", "NA", :(~0), nothing, missing, 0, 0.0)
    for (zero, forms) in ((false, full_forms), (true, zero_forms))
        canonical = zero ? :zero : :all
        for form in forms
            @test GLLVModels._isdm_re_form_zero(form) === zero
            for scale in (:link, :response)
                expected = predict(fit; type = scale, re_form = canonical)
                @test predict(fit; type = scale, re_form = form) == expected
                @test predict(fit; type = String(scale), re_form = form) == expected
                @test fitted(fit; type = String(scale), re_form = form) == expected
                @test predict(fit; newdata = subset, type = String(scale), re_form = form) ==
                      predict(fit; newdata = subset, type = scale, re_form = canonical)
            end
        end
    end
    @test predict(fit; type = SubString("link!", 1, 4), re_form = SubString("all!", 1, 3)) == conditional
    for bad in (:unknown, "unknown", "", "Link")
        @test_throws ArgumentError predict(fit; type = bad)
        @test_throws ArgumentError fitted(fit; type = bad)
    end
    for bad in (false, true, :intercept, "other", "~1", 1, :(~1), :(~false), :(x ~ 0), Expr(:call))
        @test_throws ArgumentError GLLVModels._isdm_re_form_zero(bad)
        @test_throws ArgumentError predict(fit; re_form = bad)
        @test_throws ArgumentError fitted(fit; re_form = bad)
    end
    @test_throws ArgumentError predict(fit; type = "response", se_fit = true)
    @test_throws ArgumentError predict(fit; newdata = subset, type = "link", se_fit = true)
end

end
