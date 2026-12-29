using DelimitedFiles, GLLVModels, Test

@testset "Count latent predictor diagnostics" begin
    G = GLLVModels
    path = joinpath(@__DIR__, "..", "fixtures", "nb2-lv-boundary.csv")
    rows, header = readdlm(path, ',', Any; header=true)
    data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
    formula = :(responses(a,b,c,d) ~ 1 + latent(1|unit, d=1, lv=~x))
    fit = gllvm(formula, data; family=nbinom2(), unit=:unit, se=false, iterations=300)

    native = check_gllvmTMB(fit)
    @test native.sanity.converged
    @test native.sanity.pd_hessian === missing
    @test native.diagnose.convergence_status == "boundary"
    @test native.pass === false
    @test fit_diagnostic_table(fit).check[1] == "converged"
    @test fit_diagnostic_table(fit).status[1] === :pass
    @test fit_diagnostic_table(fit).status[5] === :fail

    table = check_gllvmTMB(fit; format=:table)
    @test fit_diagnostic_table(fit; format=:table) == table
    by_name = Dict(zip(table.component, table.status))
    @test by_name["optimizer_convergence"] == "PASS"
    @test by_name["convergence_status"] == "WARN"
    @test by_name["near_zero_psi_unit"] == "WARN"
    @test by_name["boundary_phi_nbinom2_a"] == "PASS"
    @test all(name -> by_name["boundary_phi_nbinom2_$name"] == "WARN", ("b", "c", "d"))
    @test by_name["pd_hessian"] == "WARN"
    @test !G._count_lv_size_boundary(prevfloat(1e4), 1e4)
    @test G._count_lv_size_boundary(1e4, 1e4)
    @test G._count_lv_size_boundary(nextfloat(1e4), 1e4)
    @test_throws ArgumentError check_gllvmTMB(fit; format=:unknown)
    @test_throws ArgumentError check_gllvmTMB(fit; format=:table, phi_nbinom2_ceiling_thresh=-1)
end
