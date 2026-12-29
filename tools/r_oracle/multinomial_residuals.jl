using CategoricalArrays, DelimitedFiles, GLLVModels, Random, StatsModels, Test

read_expected(path) = readdlm(path, '\t'; header = true)

@testset "Multinomial contrast residuals" begin
    raw = readdlm(ARGS[1], '\t'; skipstart = 1)
    order = [5:120; 1:4]
    unit = Int.(raw[order, 1])
    value = categorical(Union{Missing,String}[u == 29 ? missing : String(v)
                                               for (u, v) in zip(unit, raw[order, 3])];
                        levels = ["frugivore", "insectivore", "granivore", "unused"])
    data = (; unit, response = String.(raw[order, 2]), value, bill = Float64.(raw[order, 4]))
    importance = repeat([1., 0.5, 0.], 40)
    for policy in ("drop", "include"), weighted in (false, true)
        fit = gllvm(@formula(value ~ 1 + bill), data; unit = :unit, response = :response,
                    family = multinomial(baseline = "granivore"), missing = miss_control(response = policy),
                    weights = weighted ? repeat(importance; inner = 2) : nothing)
        default = diagnostic_table(residuals(fit))
        @test all(ismissing, default.residual)
        @test count(==("missing_response"), default.status) == (policy == "include" ? 2 : 0)
        @test all(iszero, default.observed[default.status .== "missing_response"])
        @test all(ismissing, default.seed)
        @test diagnostic_table(residuals(fit); table = :check_gllvmTMB).component == ["convergence_status"]
        @test_throws ArgumentError residuals(fit; type = :pearson)
        @test_throws ArgumentError residuals(fit; trait = "unknown")
        @test_throws ArgumentError residuals(fit; response = "diet:frugivore", trait = "diet:frugivore")
        @test_throws ArgumentError residuals(fit; type = :simulation_rank, nsim = 1)
        @test_throws ArgumentError residuals(fit; type = :simulation_rank, nsim = 9, ndraws = 10)
        label = weighted ? "TRUE" : "FALSE"
        for reference in ARGS[2:end], mode in (:randomized_quantile, :simulation_rank)
            full = diagnostic_table(residuals(fit; type = mode, nsim = 9, seed = 81, scale = :uniform))
            target = "resid-$policy-$label-$mode.tsv"
            expected, header = read_expected(joinpath(reference, target))
            @test propertynames(full) == Tuple(Symbol.(vec(header)))
            @test full.var".row" == expected[:, 1]
            @test full.trait == expected[:, 2]
            @test full.trait_id == expected[:, 3]
            @test full.family_id == expected[:, 4]
            @test full.family == expected[:, 5]
            @test full.link_id == expected[:, 6]
            @test full.observed == expected[:, 7]
            @test full.status == expected[:, 12]
            @test full.method == expected[:, 14]
            @test ismissing.(full.u) == (expected[:, 10] .== "NA")
            if mode === :simulation_rank
                measured = findall(==("ok"), full.status)
                @test full.u[measured] ≈ Float64.(expected[measured, 10]) atol=2e-15 rtol=0
                @test full.u[measured] == full.residual[measured]
                Random.seed!(432)
                expected_next = rand()
                Random.seed!(432)
                normal = diagnostic_table(residuals(fit; type = mode, ndraws = 9, seed = 81,
                                                     condition_on_RE = false))
                @test rand() == expected_next
                @test isequal(normal.u, full.u)
                @test all(!, normal.condition_on_RE)
                normal_ref, _ = read_expected(joinpath(reference, "resid-normal-$policy-$label-$mode.tsv"))
                @test normal.residual[measured] ≈ Float64.(normal_ref[measured, 11]) atol=2e-13 rtol=0
                filter = ["unmatched", "diet:frugivore", "diet:frugivore"]
                selected = diagnostic_table(residuals(fit; type = mode, nsim = 9, seed = 81,
                                                       scale = :uniform, response = filter))
                @test isequal(selected, diagnostic_table(
                    residuals(fit; type = mode, nsim = 9, seed = 81, scale = :uniform, trait = filter)))
                ref, _ = read_expected(joinpath(reference, "resid-selected-$policy-$label-$mode.tsv"))
                check = findall(==("ok"), selected.status)
                @test selected.var".row" == ref[:, 1]
                @test selected.u[check] ≈ Float64.(ref[check, 10]) atol=2e-15 rtol=0
                @test selected.u[first(check)] == full.u[first(measured)]
                @test any(!isequal(selected.u[i], full.u[selected.var".row"[i]]) for i in check)
            end
        end
    end
end
