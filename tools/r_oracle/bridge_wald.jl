# Compare ordinary Julia with the genuine JuliaCall oracle in bridge_wald.R.
using DelimitedFiles, GLLVModels, Test

source, reference = ARGS
@testset "Ordinary Wald intervals on the R Julia-engine report" begin
    for tag in ("gaussian", "poisson", "poisson-masked")
        @testset "$tag" begin
            payload(field) = readdlm(joinpath(source, "$tag-payload-$field.tsv"), '\t')
            y = payload("y")
            unit = vec(payload("units"))
            data = (; unit, r3 = y[1,:], r1 = y[2,:], r4 = y[3,:], r2 = y[4,:])
            form = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
            mask = tag == "poisson-masked" ? Bool.(payload("mask")) : nothing
            call = if tag == "gaussian"
                fit = gllvm(form, data; unit = :unit)
                (; kwargs...) -> confint(fit; kwargs...)
            else
                fit = if mask === nothing
                    gllvm(form, data; unit = :unit, family = GLLVModels.Poisson())
                else
                    gllvm(@formula(value ~ 1), y, (;); K = 1, family = GLLVModels.Poisson(), mask)
                end
                (; kwargs...) -> confint(fit, y; mask, kwargs...)
            end
            oracle = readdlm(joinpath(reference, "$tag.tsv"), '\t', Any; skipstart = 1)
            rule = :gllvmtmb_julia
            @test confint === StatsAPI.confint
            native = call()
            @test native isa NamedTuple
            @test native.term == call(method = :wald, rule = :native).term
            if tag == "gaussian"
                @test "beta[1]" in native.term
                @test "b_fix[1]" in call(parm = "b_fix[1]", format = :matrix).rownames
                @test_throws ArgumentError call(; rule, parm = "beta[1]")
            else
                @test length(call(parm = "Lambda").term) == 4
            end
            @test_throws ArgumentError call(; rule = :unknown)
            @test_throws "GJL-GATE-NO-CI-PAYLOAD" call(; rule, method = "stored")
            @test_throws ArgumentError call(; rule, method = :profile)
            @test_throws ArgumentError call(; rule, method = :bootstrap)
            for level in (0.95, 0.9)
                target = oracle[oracle[:, 1] .== level, :]
                bounds = call(; rule, level)
                expected = Float64.(target[:, 3:4])
                @test maximum(abs, Matrix(bounds) - expected) < 1e-7
                @test bounds.rownames == target[:, 2]
                @test bounds.colnames == (level == 0.95 ? ("2.5 %", "97.5 %") : ("5.0 %", "95.0 %"))
                @test bounds.ci_method == ["wald"] == unique(target[:, 5])
                @test bounds.ci_status == ["available"] == unique(target[:, 6])
                @test bounds.ci_note == [""]
                @test call(; rule, level, method = "wald") == bounds
                idx = [lastindex(bounds.rownames), 1, lastindex(bounds.rownames)]
                terms = bounds.rownames[idx]
                numeric = call(; rule, level, parm = Float64.(idx))
                named = call(; rule, level, parm = terms)
                @test numeric.rownames == named.rownames == terms
                @test Matrix(numeric) == Matrix(named) == Matrix(bounds)[idx, :]
                @test bounds[terms[1], bounds.colnames[2]] == bounds[idx[1], 2]
                empty = call(; rule, level, parm = Int[])
                @test size(empty) == (0, 2)
                @test isempty(empty.ci_method) && isempty(empty.ci_status) && isempty(empty.ci_note)
            end
            for bad in (0, -1, 42, 1.2, missing, NaN, true, "Lambda")
                @test_throws ArgumentError call(; rule, parm = bad)
            end
        end
    end
end
