# Verify the ordinary wide rank selection against R's two BIC conventions.
using DelimitedFiles, GLLVModels, Test

fixture, reference = ARGS[1:2]
values, header = readdlm(fixture, ',', Float64; header = true)
@assert vec(header) == ["id", "a", "b", "c", "d"]
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4], d = values[:, 5])
formula = :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false))

@testset "Wide Gaussian rank selection" begin
    tab, header = readdlm(reference, ',', Any; header = true)
    @test vec(header) == ["rank", "npar", "loglik", "aic", "bic", "bic_sites", "aicc",
                          "selected_cells", "selected_units", "selected_aicc"]
    cells = select_lv(formula, wide; unit = :id, d_max = 2, criterion = "bic")
    units = select_lv(formula, wide; unit = :id, d_max = 2)
    @test cells.criterion == :bic && units.criterion == :bic_sites
    @test cells.K == units.K == tab[:, 1]
    @test all(cells.converged) && all(units.converged)
    @test cells.nparams == units.nparams == tab[:, 2]
    @test cells.loglik == units.loglik
    for (col, got) in ((3, cells.loglik), (4, cells.aic), (5, cells.bic), (6, units.bic_sites), (7, cells.aicc))
        difference = maximum(abs.(got .- tab[:, col]))
        @info "Maximum absolute Gaussian rank-selection difference" column = header[col] difference
        @test difference < 1e-4
    end
    @test cells.best_k == only(cells.K[tab[:, 8] .== "TRUE"])
    @test units.best_k == only(units.K[tab[:, 9] .== "TRUE"])
    if "--separates-criteria" in ARGS
        @test cells.best_k == 1 && units.best_k == 2
    end
    @test loglikelihood(cells.best) == cells.loglik[findfirst(==(cells.best_k), cells.K)]
    @test nobs(cells.best) == 4 * length(wide.id)
    @test size(predict(cells.best)) == (4, length(wide.id))
    @test_throws ArgumentError select_lv(formula, wide; unit = :id, d_max = 4)
    @test_throws ArgumentError select_lv(formula, wide; unit = :id, d_max = true)
    by_aicc = select_lv(formula, wide; unit = :id, d_max = 2, criterion = "aicc", exclude_nonpd = true)
    @test by_aicc.criterion == :aicc
    @test by_aicc.best_k == only(by_aicc.K[tab[:, 10] .== "TRUE"])
    @test by_aicc.pd_hessian == [true, true]
    @test_throws ArgumentError select_lv(:(responses(a, b, c, d) ~ 1 + latent(1 | id, unique = true)),
                                         wide; unit = :id, d_max = 2)
end
