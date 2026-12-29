using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
src = joinpath("test", "fixtures")
data = readdlm(joinpath(src, "cross_lineage_p1_data.csv"), ',', Any; skipstart = 1)
K_r, header = readdlm(joinpath(src, "cross_lineage_p1_K.csv"), ',', Float64; header = true)
species = String.(vec(header))
traits = String.(unique(data[:, 2]))
p = length(traits)
Y = reshape(Float64.(data[:, 4]), p, :)
groups = [only(findall(==(label), species)) for label in data[1:p:end, 3]]

corr1d(n, ell) = [exp(-abs(i - j) / ell) for i in 1:n, j in 1:n]
grid = range(-1, 1; length = 8)
W = [exp(-abs(x - y) / 0.35) for x in grid, y in grid]
K = make_cross_kernel(corr1d(8, 2), corr1d(8, 3), W; rho = 0.6)
Kfit = readdlm(joinpath(out, "K-fit.csv"), ',', Float64)
fit = fit_kernel_latent_gllvm(Y, Kfit, groups, 3; name = :cross, g_tol = 1e-8,
                              iterations = 2000)
table(file) = readdlm(joinpath(out, file), ',', Any; header = true)
function numeric_matrix(file)
    values, _ = table(file)
    return Float64.(values[:, 2:end])
end

@testset "Pinned cross-lineage Gaussian kernel and covariance" begin
    @test maximum(abs, K - K_r) < 1e-13
    @test maximum(abs, Kfit - K_r - 1e-8I) < 1e-12
    @test fit.converged && fit.hessian_positive_definite
    @test abs(fit.loglik - parse(Float64, strip(read(joinpath(out, "loglik.txt"), String)))) < 1e-8

    γ = extract_Gamma(fit; level = :cross, row_traits = traits[2:-1:1], col_traits = traits[4:-1:3],
                      trait_names = traits)
    @test maximum(abs, γ - numeric_matrix("gamma.csv")) < 3e-6
    modules = extract_coevolution_modules(fit; level = :cross, row_traits = traits[1:2],
                                         col_traits = traits[3:4], trait_names = traits)
    @test maximum(abs, modules.R - numeric_matrix("correlation.csv")) < 1e-6
    values, names = table("modules.csv")
    for key in (:module, :component, :singular_value, :squared_share)
        r = values[:, only(findall(==(string(key)), vec(names)))]
        j = getproperty(modules.modules, key)
        if eltype(j) <: Real
            @test maximum(abs, j - Float64.(r)) < 1e-6
        else
            @test j == r
        end
    end

    cross = predict_cross_covariance(fit, K; level = :cross, row_levels = [3, 1],
                                     col_levels = [10, 9], row_traits = traits[2:-1:1],
                                     col_traits = traits[4:-1:3], trait_names = traits)
    r, names = table("cross.csv")
    @test size(r, 1) == length(cross.covariance) == 16
    records = Dict(Tuple(r[i, 2:5]) => r[i, 6:8] for i in axes(r, 1))
    @test length(records) == 16
    for i in eachindex(cross.covariance)
        key = (species[cross.row_level[i]], species[cross.col_level[i]],
               traits[cross.row_trait[i]], traits[cross.col_trait[i]])
        kernel, shape, covariance = records[key]
        @test abs(cross.kernel_value[i] - kernel) < 1e-13
        @test abs(cross.gamma_shape[i] - shape) < 3e-6
        @test abs(cross.covariance[i] - covariance) < 3e-6
    end
    println("Maximum shape covariance error: ", maximum(abs, γ - numeric_matrix("gamma.csv")))
end

@testset "Public fitted-kernel table in pinned R order" begin
    source = SourceCovariance(K_r; groups, name = :cross, mode = :latent, rank = 3)
    public_fit = gllvm(@formula(value ~ 1), Y, NamedTuple(); sources = [source],
                       g_tol = 1e-8, iterations = 2000)
    @test public_fit.converged && public_fit.hessian_positive_definite
    base = (; level_names = species, trait_names = traits,
             row_traits = traits[2:-1:1], col_traits = traits[4:-1:3], rho = 0.6,
             host_levels = species[1:8], partner_levels = species[9:16])
    selected = predict_cross_covariance(public_fit; level = "cross", base...,
                                       row_levels = species[[3, 1]], col_levels = species[[10, 9]])
    @test selected == predict_cross_covariance(public_fit; level = :phy, base...,
                                       row_levels = [3, 1], col_levels = [10, 9])
    all_pairs = predict_cross_covariance(public_fit; level = :cross, base...)
    plain_source = SourceCovariance(K_r; groups, name = :plain, mode = :latent, rank = 3)
    plain = gllvm(@formula(value ~ 1), Y, NamedTuple(); sources = [plain_source],
                  g_tol = 1e-8, iterations = 2000)
    @test plain.converged
    generic = predict_cross_covariance(plain; level = :plain, level_names = species,
        trait_names = traits, row_levels = species[1:2], col_levels = species[1:2],
        row_traits = traits[1:2], col_traits = traits[1:2])
    for (actual, file) in ((selected, "cross.csv"), (all_pairs, "cross-defaults.csv"),
                            (generic, "cross-plain.csv"))
        expected, names = table(file)
        @test string.(collect(keys(actual))) == vec(names)
        @test length(actual.covariance) == size(expected, 1)
        for key in (:component, :row_level, :col_level, :row_trait, :col_trait)
            i = only(findall(==(string(key)), vec(names)))
            @test getproperty(actual, key) == expected[:, i]
        end
        @test maximum(abs, actual.kernel_value - Float64.(expected[:, 6])) < 1e-13
        @test maximum(abs, actual.gamma_shape - Float64.(expected[:, 7])) < 4e-6
        @test maximum(abs, actual.covariance - Float64.(expected[:, 8])) < 4e-6
        @test string.(actual.kernel_includes_rho) == lowercase.(string.(expected[:, 10]))
        if actual === generic
            @test all(ismissing, actual.rho)
            @test all(==("NA"), expected[:, 9])
        else
            @test actual.rho == expected[:, 9]
        end
    end
end
