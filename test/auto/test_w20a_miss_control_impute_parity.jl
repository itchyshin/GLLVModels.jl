module TestW20AMissControlImputeParity

using Test
using Random: Xoshiro
using GLLVModels: miss_control, impute_model
using Distributions: Normal, Binomial, Bernoulli
using StatsModels: @formula, FormulaTerm, Term

@testset "Missing-data policy and Gaussian imputation" begin
    rng = Xoshiro(1226)
    for response in (:drop, :include), predictor in (:fail, :model)
        ctrl = miss_control(; response, predictor, engine = :laplace)
        fields = (ctrl.response, ctrl.predictor, ctrl.engine)
        @test fields isa NTuple{3, String}
        @test fields == (String(response), String(predictor), "laplace")
    end
    @test miss_control(response = SubString("include", 1), predictor = :model).response == "include"

    for (key, value) in ((:response, :keep), (:predictor, :drop), (:engine, :em),
                         (:engine, :profile), (:engine, :unknown), (:estimator, :REML))
        errors = map((value, String(value))) do arg
            try
                miss_control(; key => arg)
            catch err
                err
            end
        end
        @test all(err -> err isa ArgumentError, errors)
        @test sprint(showerror, first(errors)) == sprint(showerror, last(errors))
    end

    f = @formula(x ~ z + w)
    for family in (Normal(), Normal(randn(rng), 2), Normal, :gaussian, "gaussian")
        imp = impute_model(f; family)
        @test (imp.lhs, imp.rhs, imp.intercept, imp.family) == (:x, [:z, :w], true, :gaussian)
    end
    for family in (Binomial, Binomial(), Bernoulli, Bernoulli(), :binomial, "binomial",
                   :cumulative_logit, :categorical, missing)
        err = try
            impute_model(f; family)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Normal()", sprint(showerror, err))
    end

    @test_throws ArgumentError impute_model(@formula(x ~ x + z))
    @test_throws ArgumentError impute_model(@formula(x ~ 0))
    @test !impute_model(@formula(x ~ 0 + z)).intercept
    @test impute_model(@formula(x ~ 1)).intercept

    # The macro removes repeats. Construct a raw RHS to exercise the guard.
    @test @formula(x ~ z + z) == @formula(x ~ z)
    repeated = FormulaTerm(Term(:x), (Term(:z), Term(:w), Term(:z)))
    @test_throws ArgumentError impute_model(repeated)
end

end
