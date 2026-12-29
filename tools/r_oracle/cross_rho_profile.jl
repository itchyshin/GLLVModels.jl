using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
data = readdlm("test/fixtures/cross_lineage_p1_data.csv", ',', Any; skipstart = 1)
species = unique(data[:, 3])
p = length(unique(data[:, 2]))
Y = reshape(Float64.(data[:, 4]), p, :)
groups = Int[findfirst(==(label), species) for label in data[1:p:end, 3]]
corr1d(n, ell) = [exp(-abs(i - j) / ell) for i in 1:n, j in 1:n]
A_H, A_P = corr1d(8, 2), corr1d(8, 3)
locations = range(-1, 1; length = 8)
W = [exp(-abs(x - y) / 0.35) for x in locations, y in locations]
grid = [0.65, -0.8, 0.1, -0.3, 0.3, 0.85]

function refit(K, rho)
    rho == 0.1 && throw(ArgumentError("deliberately refused grid point"))
    kernel = K + 1e-8I
    source = SourceCovariance(kernel; groups, name = :cross, rank = 3)
    fit = gllvm(@formula(value ~ 1), Y, NamedTuple(); sources = [source],
                g_tol = 1e-8, iterations = 2000)
    return (; loglik = fit.loglik, converged = fit.converged,
            pd_hessian = fit.hessian_positive_definite, sigma_eps = fit.sigma_eps)
end

csv(file) = readdlm(joinpath(out, file), ',', Any; header = true)
function check_interval(got, file)
    pinned, names = csv(file)
    @test string.(collect(keys(got))) == vec(names)
    for (i, x) in pairs(values(got))
        if x isa Bool
            @test x == (uppercase(string(pinned[1, i])) == "TRUE")
        else
            @test abs(x - Float64(pinned[1, i])) < 1e-6
        end
    end
end

@testset "Pinned fixed-kernel profile and interval" begin
    prof = profile_cross_rho(A_H, A_P, W, grid, refit; keep_fits = true,
                             metrics = f -> (; residual_sd = f.sigma_eps))
    jt = prof.table
    pinned, names = csv("profile-rho.csv")
    @test string.(collect(keys(jt))) == vec(names)
    @test jt.rho == pinned[:, 1] == grid
    @test jt.status[3] === :error
    for key in (:logLik, :relative_logLik, :delta_deviance, :residual_sd)
        i = only(findall(==(string(key)), vec(names)))
        r = pinned[:, i]
        j = getproperty(jt, key)
        finite = map(x -> x isa Real && isfinite(x), r)
        @test all(x -> ismissing(x) || !isfinite(x), j[.!finite])
        @test maximum(abs, Float64.(j[finite]) - Float64.(r[finite])) < 2e-5
    end
    @test prof.fits[3] === nothing
    @test all(f -> f.converged && f.pd_hessian, skipmissing(replace(prof.fits, nothing => missing)))
    @test prof.best_rho == only(jt.rho[uppercase.(string.(pinned[:, 5])) .== "TRUE"])
    @test count(jt.is_best) == 1
    check_interval(profile_cross_rho_ci(jt.rho, jt.delta_deviance), "profile-ci.csv")
    toy = profile_cross_rho_ci([0.75, -0.75, 0.25, NaN, -0.25, 0],
                               [6, 7, 2, NaN, 1.5, 0]; level = 0.9)
    check_interval(toy, "profile-ci-toy.csv")
    @test toy.lower_bounded && toy.upper_bounded
end
