using DelimitedFiles, GLLVModels, Random, SHA, Test, TOML

struct XVerifyNB2MidpointRNG <: AbstractRNG end
Random.rand(::XVerifyNB2MidpointRNG) = 0.5

@testset "NB2 per-trait dispersion post-fit parity" begin
    fixture_root = joinpath(@__DIR__, "..", "fixtures")
    directory = joinpath(fixture_root, "xverify_nb2_postfit")
    tab(name) = first(readdlm(joinpath(directory, name * ".tsv"), '\t'; header = true))

    data = TOML.parsefile(joinpath(fixture_root, "nb2_interior_n200_seed46.toml"))
    p, n, K = data["p"], data["n"], data["K"]
    Y = reshape(Int.(data["Y_column_major"]), p, n)
    @test bytes2hex(sha256(reinterpret(UInt8, vec(Float64.(Y))))) == data["data_sha256"]

    fit = fit_gllvm(Y; family = GLLVModels.NegativeBinomial(), K = K,
                    disp_group = :species, g_tol = 1e-7, iterations = 800)
    @test fit isa NBGroupedFit
    @test fit.converged
    @test !any(fit.dispersion_boundary)

    r_fit = only(eachrow(tab("r-fit")))
    r_loglik, r_objective, r_convergence, r_gradient, r_min, r_max, r_sha = r_fit
    @test r_sha == "0e60c077003aec9b3b138ace1e6bfd416ac72031"
    @test r_convergence == 0
    @test isfinite(r_gradient)
    @test 0 < r_min <= r_max < 1e3
    @test abs(r_loglik + r_objective) <= 1e-8
    @test abs(fit.loglik - r_loglik) <= 1e-6 * abs(r_loglik)

    r_dispersion = tab("r-dispersion")
    traits = ["t$t" for t in 1:p]
    @test String.(r_dispersion[:, 1]) == traits
    r_size = Float64.(r_dispersion[:, 2])
    @test maximum(abs.(fit.r_group[fit.group] .- r_size) ./ r_size) <= 1e-3

    keys = [(site, trait) for site in 1:n for trait in traits]
    for (label, file, actual) in (
        ("conditional response predictions", "r-predict", predict(fit, Y; type = :response)),
        ("midpoint quantile residuals", "r-residual",
         residuals(fit, Y; type = :dunnsmyth, rng = XVerifyNB2MidpointRNG())),
    )
        @testset "$label" begin
            r = tab(file)
            r_keys = [(Int(row[1]), String(row[2])) for row in eachrow(r)]
            @test length(r_keys) == length(unique(r_keys)) == length(keys)
            @test Set(r_keys) == Set(keys)
            values = Dict(zip(r_keys, Float64.(r[:, 3])))
            reference = getindex.(Ref(values), keys)
            estimate = vec(actual)
            bound = 1e-6 .+ 1e-4 .* max.(abs.(estimate), abs.(reference))
            @test maximum(abs.(estimate .- reference) ./ bound) <= 1
        end
    end
end
