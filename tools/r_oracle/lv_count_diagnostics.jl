# julia --project lv_count_diagnostics.jl interior.csv boundary.csv poisson.csv output-dir
using DelimitedFiles, Distributions, GLLVModels, Test

function read_lv_count_diagnostic_table(path, sep)
    table, header = readdlm(path, sep, Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(table))))
end

function lv_count_diagnostic_formula(data, family, se, layout, cap)
    names = [key for key in keys(data) if key ∉ (:unit, :x)]
    if layout === :wide
        lhs = Expr(:call, :responses, names...)
        f = :($lhs ~ 1 + latent(1 | unit, d=1, lv=~x))
        return gllvm(f, data; unit=:unit, family, se, iterations=cap ? 1 : 300)
    end
    labels = string.(names)
    n, p = length(data.unit), length(labels)
    long = (unit=reverse(repeat(data.unit; outer=p)), response=reverse(repeat(labels; inner=n)),
            x=reverse(repeat(data.x; outer=p)), value=reverse(vcat((data[key] for key in names)...)))
    return gllvm(:(value ~ 0 + response + latent(0+response|unit, d=1, lv=~x)), long;
                 unit=:unit, response=:response, family, se, iterations=cap ? 1 : 300)
end

function check_lv_count_reports(interior, boundary, poisson_data, out)
    cases = [
        ("interior", interior, nbinom2(), true, :wide, false),
        ("skipped", interior, nbinom2(), false, :long, false),
        ("boundary", boundary, nbinom2(), false, :wide, false),
        ("boundary_se", boundary, nbinom2(), true, :long, false),
        ("poisson", poisson_data, Poisson(), true, :long, false),
        ("capped", interior, nbinom2(), false, :wide, true),
    ]
    for (case, data, family, se, layout, cap) in cases
        @testset "$case" begin
            fit = lv_count_diagnostic_formula(data, family, se, layout, cap)
            readref(name) = read_lv_count_diagnostic_table(joinpath(out, "$name.tsv"), '\t')
            reference = readref(case)
            table = check_gllvmTMB(fit; format=:table)
            r = Dict(k => i for (i,k) in enumerate(reference.component))
            j = Dict(k => i for (i,k) in enumerate(table.component))
            fields = keys(table)
            @test fields == (:component,:status,:value,:threshold,:message,:action)
            @test allunique(table.component)
            @test all(k -> haskey(r,k), table.component)
            @test table.status[j["optimizer_convergence"]] == reference.status[r["optimizer_convergence"]]
            @test table.value[j["convergence_status"]] == reference.value[r["convergence_status"]]
            @test table.status[j["convergence_status"]] == reference.status[r["convergence_status"]]
            cap && continue
            @test table.status[j["max_gradient"]] == reference.status[r["max_gradient"]]
            @test table.value[j["boundary_flags"]] == reference.value[r["boundary_flags"]]
            @test table.status[j["near_zero_psi_unit"]] == reference.status[r["near_zero_psi_unit"]]
            for key in filter(k -> startswith(k,"boundary_phi_nbinom2_"), table.component)
                @test table.status[j[key]] == reference.status[r[key]]
                @test parse(Float64,table.threshold[j[key]]) == reference.threshold[r[key]]
            end
            @test table.status[j["sdreport"]] == reference.status[r["sdreport"]]
            if case == "boundary_se"
                # The independently fitted near-flat directions can have different curvature.
                @test table.value[j["pd_hessian"]] == "FALSE"
                @test reference.value[r["pd_hessian"]] == "TRUE"
                @test table.value[j["max_fixed_se"]] == "NA"
                @test reference.status[r["max_fixed_se"]] == "PASS"
            else
                for key in ("pd_hessian", "max_fixed_se")
                    @test table.status[j[key]] == reference.status[r[key]]
                end
            end
            if case == "interior"
                @test parse(Float64,table.value[j["max_fixed_se"]]) ≈ reference.value[r["max_fixed_se"]] atol=5e-4
                custom = check_gllvmTMB(fit; format=:table, phi_nbinom2_ceiling_thresh=1)
                ref_custom = readref("custom")
                ref_status = Dict(zip(ref_custom.component,ref_custom.status))
                for key in filter(k -> startswith(k,"boundary_phi_nbinom2_"), table.component)
                    @test custom.status[j[key]] == ref_status[key]
                end
                @test custom.value[j["convergence_status"]] == table.value[j["convergence_status"]]
            end
        end
    end
end

@testset "Count latent predictor diagnostics against pinned R" begin
    check_lv_count_reports((read_lv_count_diagnostic_table(path, ',') for path in ARGS[1:3])..., ARGS[4])
end
