using DelimitedFiles, GLLVModels, Test
using Distributions: Poisson
using StatsModels: nobs

oracle, fixtures... = ARGS
wide_formula = :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false))
long_formula = @formula(value ~ 1)
for fixture in fixtures
    @testset "Same Gaussian ranks from both layouts: $(basename(fixture))" begin
        raw, _ = readdlm(fixture, ',', Float64; header=true)
        wide = (; id=Int.(raw[:, 1]), a=raw[:, 2], b=raw[:, 3], c=raw[:, 4], d=raw[:, 5])
        long = (; unit=reverse(repeat(wide.id, 4)),
                response=reverse(repeat(["a","b","c","d"]; inner=length(wide.id))),
                value=reverse(vcat(wide.a, wide.b, wide.c, wide.d)))
        reference, _ = readdlm(joinpath(oracle, "pin", basename(fixture)), ',', Any; header=true)
        @test read(joinpath(oracle,"pin",basename(fixture))) ==
              read(joinpath(oracle,"naming",basename(fixture)))
        for criterion in (:bic_sites, :bic, :aicc)
            long_selection = select_lv(long_formula, long; d_max=2, criterion, pd_hessian=true)
            wide_selection = select_lv(wide_formula, wide; unit=:id, d_max=2, criterion, pd_hessian=true)
            rows = reference[reference[:, 1] .== string(criterion), :]
            @test long_selection.K == wide_selection.K == rows[:, 2]
            @test long_selection.nparams == wide_selection.nparams == rows[:, 3]
            @test long_selection.criterion === wide_selection.criterion === criterion
            @test long_selection.converged == wide_selection.converged == [true, true]
            @test long_selection.pd_hessian == wide_selection.pd_hessian
            @test findfirst(value -> value in ("TRUE", true), rows[:, 9]) == long_selection.best_k == wide_selection.best_k
            for (i, field) in enumerate((:loglik, :aic, :bic, :bic_sites, :aicc))
                @test getproperty(long_selection, field) == getproperty(wide_selection, field)
                @test getproperty(long_selection, field) ≈ Float64.(rows[:, i + 3]) atol=2e-6 rtol=0
            end
            @test nobs(long_selection.best) == nobs(wide_selection.best) == length(long.value)
            @test long_selection.best.units == wide_selection.best.units == wide.id
            @test long_selection.best.traits == wide_selection.best.traits == ["a","b","c","d"]
            @test predict(long_selection.best) == predict(wide_selection.best)
            @test extract_Sigma(long_selection.best).Sigma == extract_Sigma(wide_selection.best).Sigma
        end
        @test_throws ArgumentError select_lv(long_formula, long; d_max=2, family=Poisson())
        @test_throws ArgumentError select_lv(@formula(value ~ 0), long; d_max=2)
        @test_throws ArgumentError select_lv(@formula(value ~ unit), long; d_max=2)
        @test_throws ArgumentError select_lv(long_formula, long; d_max=true)
        @test_throws ArgumentError select_lv(long_formula, long; d_max=4)
        duplicate = map(col -> vcat(col, last(col)), long)
        incomplete = map(col -> col[2:end], long)
        missing_value = merge(long, (; value=vcat(missing, long.value[2:end])))
        @test_throws ArgumentError select_lv(long_formula, duplicate; d_max=2)
        @test_throws ArgumentError select_lv(long_formula, incomplete; d_max=2)
        @test_throws ArgumentError select_lv(long_formula, missing_value; d_max=2)
    end
end
