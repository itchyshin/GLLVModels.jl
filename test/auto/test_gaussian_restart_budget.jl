using DelimitedFiles, GLLVModels, LinearAlgebra, Test

# One training fit from a simulated dataset (study seed 6, fold 4 held out, candidate ranks left 2 / right 1).
# With the old caps of 210, 145 and 145 iterations none of the three attempts converged, so the restart
# had no winner. With 500 iterations per attempt, the same cap as the default fit, one attempt converges.
@testset "Gaussian kernel restart attempts each get the default 500-iteration cap" begin
    assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
    asset(name) = joinpath(assets, "structured-rank-two-kernel-$name.csv")
    all_rows = [
        "-1.137837 4.182164 1.054626 1.217765 -0.391839", "NA 0.740192 -1.047462 1.027389 0.401294",
        "1.187911 -1.879571 -1.153661 1.423912 2.053766", "3.081146 -2.648509 -1.591704 1.621134 1.056312",
        "0.302847 -3.018932 -1.276768 0.83223 2.310712", "0.858168 -2.811135 -1.293816 2.018931 3.196504",
        "-1.838789 0.934375 -0.319836 1.215478 1.421947", "-2.804301 -1.423244 0.212952 1.92191 1.8192",
        "1.414904 -2.054816 -0.989936 0.259739 0.909403", "2.102493 -1.112831 -1.400906 1.687998 1.006389",
        "-0.633234 1.453288 0.662046 2.264298 -1.072552", "-1.482038 2.536547 0.819006 1.303315 -1.25365",
        "-0.684964 0.924443 0.209141 NA -0.234621", "-1.932366 1.090113 -0.297442 1.865832 -0.417145",
        "-1.432033 2.669659 0.360718 1.394937 -0.360184",
    ]
    cells = [split(line) for line in all_rows]
    Yt = permutedims(Matrix{Union{Missing,Float64}}(
        [x == "NA" ? missing : parse(Float64, x) for x in [cells[i][j] for i in eachindex(cells), j in 1:5]]))
    @test size(Yt) == (5, 15)
    mask = .!ismissing.(Yt)
    groups = collect(1:20)
    train_index = 1:15                       # groups 1 to 15 are the training groups of fold 4
    kernel(name) = readdlm(asset(name), ',', Float64) + 1e-8 * I
    sources = [SourceCovariance(kernel("left"); groups, name=:left, rank=2, unique=true),
               SourceCovariance(kernel("right"); groups, name=:right, rank=1, unique=true)]
    fit_sources = GLLVModels._structured_training_sources(sources, train_index)
    result = GLLVModels._fit_two_kernel_gaussian_restarts(Yt, mask, fit_sources;
        coefficient_names=nothing, sigma_eps_fixed=0.25, g_tol=1e-6)
    @test [a.budget for a in result.attempts] == [500, 500, 500]
    @test result.fit !== nothing
    @test result.fit.converged
end
