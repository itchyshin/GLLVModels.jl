using GLLVModels, Test

# Direct helper and dispatch checks matching the interval availability summary
# in docs/src/confidence-intervals.md (issue #302). No model fitting needed.
@testset "interval availability helpers and dispatch (#302)" begin
    @test GLLVModels._CONFINT_METHODS == (:wald, :profile, :bootstrap)

    derived = GLLVModels._CONFINT_DERIVED_METHODS
    @test derived.communality == (:wald, :bootstrap)
    @test derived.icc == (:wald, :bootstrap)
    @test derived.rho == (:wald, :fisher_z, :bootstrap)
    @test derived.proportion == (:wald, :bootstrap)
    @test derived.phylo_signal == (:wald, :profile, :bootstrap)

    for m in (:wald, :profile, :bootstrap)
        @test GLLVModels._confint_check_method(m, "Gaussian GllvmFit", "sigma_eps") === nothing
    end
    @test_throws ArgumentError GLLVModels._confint_check_method(
        :profile, "Gaussian GllvmFit", "communality[1]";
        available = derived.communality,
    )

    for (kind, parm) in (
        (:communality, "communality[1]"),
        (:icc, "icc[1]"),
        (:rho, "rho[1,2]"),
        (:proportion, "proportion:shared[1]"),
    )
        err = try
            GLLVModels._confint_profile_withdrawn(kind, parm)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("withdrawn", lowercase(err.msg))
    end

    @test GLLVModels._confint_parse_derived("communality[1]").kind === :communality
    @test GLLVModels._confint_parse_derived("icc[2]").kind === :icc
    @test GLLVModels._confint_parse_derived("repeatability[1]").kind === :icc
    @test GLLVModels._confint_parse_derived("rho[1,2]").kind === :rho
    @test GLLVModels._confint_parse_derived("proportion:shared[1]").kind === :proportion
    @test GLLVModels._confint_parse_derived("phylo_signal[1]").kind === :phylo_signal
    @test GLLVModels._confint_parse_derived("sigma_eps") === nothing
    @test GLLVModels._confint_parse_derived("beta[1]") === nothing

    @test hasmethod(confint, Tuple{GLLVModels.GllvmFit})
    @test hasmethod(confint, Tuple{GLLVModels.GllvmFit, Matrix{Float64}})
    @test !(GLLVModels.GaussianPerVarFit <: GLLVModels._CIFit)
    @test !hasmethod(confint, Tuple{GLLVModels.GaussianPerVarFit})
    @test !hasmethod(confint, Tuple{GLLVModels.GaussianPerVarFit, Matrix{Float64}})

    for T in (
        GLLVModels.PoissonFit,
        GLLVModels.BinomialFit,
        GLLVModels.NBFit,
        GLLVModels.GammaFit,
        GLLVModels.BetaFit,
        GLLVModels.ExponentialFit,
        GLLVModels.OrdinalFit,
        GLLVModels.OrdinalPerTraitFit,
        GLLVModels.TweedieFit,
        GLLVModels.TweedieGroupedFit,
        GLLVModels.TweediePerTraitPowerFit,
        GLLVModels.StudentTFit,
        GLLVModels.CensoredPoissonFit,
        GLLVModels.QuadraticFit,
        GLLVModels.RowEffectFit,
    )
        @test T <: GLLVModels._CIFit
        @test hasmethod(confint, Tuple{T, Matrix{Float64}})
    end
end
