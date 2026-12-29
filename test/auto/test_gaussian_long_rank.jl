using DelimitedFiles, GLLVModels, Test

@testset "Ordinary long Gaussian rank selection" begin
    input = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-unit-effect-sd.csv")
    rows, _ = readdlm(input, ',', Float64; header=true)
    wide = (; id=Int.(rows[:, 1]), a=rows[:, 2], b=rows[:, 3], c=rows[:, 4], d=rows[:, 5])
    long = (; specimen=reverse(repeat(wide.id, 4)),
             response=reverse(repeat(["a", "b", "c", "d"]; inner=length(wide.id))),
             value=reverse(vcat(wide.a, wide.b, wide.c, wide.d)))
    wide_fit = select_lv(
        :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false)),
        wide; unit=:id, d_max=2,
    )
    long_fit = select_lv(@formula(value ~ 1), long; unit=:specimen, d_max=2)
    @test long_fit.criterion === wide_fit.criterion === :bic_sites
    @test long_fit.best_k == wide_fit.best_k
    @test long_fit.loglik == wide_fit.loglik
    @test long_fit.bic_sites == wide_fit.bic_sites
    @test long_fit.best.units == wide_fit.best.units == wide.id
    @test long_fit.best.traits == wide_fit.best.traits == ["a", "b", "c", "d"]
    @test predict(long_fit.best) == predict(wide_fit.best)

    incomplete = map(column -> column[2:end], long)
    @test_throws ArgumentError select_lv(@formula(value ~ 1), incomplete; unit=:specimen, d_max=2)
end
