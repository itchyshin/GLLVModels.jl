using DelimitedFiles, Distributions, GLLVModels, Test

dir = only(ARGS)
csv(name) = readdlm(joinpath(dir, name), ',', Any; header = true)
cells, _ = csv("counts.csv")
response_names = sort!(unique(String.(cells[:, 2])))
p = length(response_names)
y = reshape(Int.(cells[:, 3]), p, :)
units = Int.(cells[1:p:end, 1])
data = merge((; unit = units), NamedTuple{Tuple(Symbol.(response_names))}(Tuple(eachrow(y))))
fit = gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)),
            data; family = Poisson(), unit = :unit)

@testset "Pinned Poisson diagnostic reports and plots" begin
    @test fit.converged
    expected, names = csv("poisson-rq-rows.csv")
    report = residuals(fit; y, response_names, seed = 92)
    rows = diagnostic_table(report)
    @test string.(collect(keys(rows))) == vec(names)
    for key in (Symbol(".row"), :trait, :trait_id, :family_id, :family, :link_id,
                :observed, :status, :scale, :method, :seed)
        col = only(findall(==(string(key)), vec(names)))
        @test getproperty(rows, key) == expected[:, col]
    end
    for (key, column) in ((:cdf_lower, 8), (:cdf_upper, 9))
        @test maximum(abs, getproperty(rows, key) - Float64.(expected[:, column])) < 2e-5
    end
    @test all(rows.cdf_lower .<= rows.u .<= rows.cdf_upper)
    @test rows.residual ≈ quantile.(Normal(), rows.u)
    qq = predictive_check(fit; y, response_names, seed = 92)
    @test rows == diagnostic_table(qq)
    qq_svg = repr(MIME"image/svg+xml"(), qq)
    @test length(findall("<circle ", qq_svg)) == 400
    write(joinpath(dir, "poisson-qq.svg"), qq_svg)

    conditional = predictive_check(fit; y, type = :rootogram, response_names,
                                   seed = 92, nsim = 400, max_count = 8)
    marginal = predictive_check(fit; y, type = :rootogram, response_names,
                                seed = 92, ndraws = 400, max_count = 8, condition_on_RE = false)
    rates = Poisson.(predict(fit, y; type = :response))
    for (plot, file) in ((conditional, "poisson-rootogram.csv"),
                         (marginal, "poisson-rootogram-marginal.csv"))
        bins = diagnostic_table(plot)
        reference, headers = csv(file)
        @test string.(collect(keys(bins))) == vec(headers)
        for (key, col) in ((:trait, 1), (:family, 2), (:count, 4), (:observed, 5), (:nsim, 8))
            @test getproperty(bins, key) == reference[:, col]
        end
        @test bins.count_label == string.(reference[:, 3])
        @test bins.root_diff ≈ sqrt.(bins.observed) .- sqrt.(bins.expected)
        @test length(findall("class=\"count-bin\"", repr(MIME"image/svg+xml"(), plot))) == 40
        for (i, name) in pairs(response_names)
            idx = bins.trait .== name
            @test sum(bins.expected[idx]) ≈ size(y, 2)
            if plot === conditional
                probs = hcat([pdf.(rates[i, :], k) for k in 0:8]..., ccdf.(rates[i, :], 8))
                expected_counts = vec(sum(probs; dims = 1))
                sem = vec(sqrt.(sum(probs .* (1 .- probs); dims = 1) / 400))
                @test maximum(abs, (bins.expected[idx] - expected_counts) ./ sem) < 6
                @test maximum(abs, (Float64.(reference[idx, 6]) - expected_counts) ./ sem) < 6
            else
                # Each of the two independent Monte Carlo means is an average of 400
                # replicates, each a sum of one Bernoulli indicator per unit and bin.
                upper_sem = sqrt(2 * size(y, 2) / (4 * 400))
                @test maximum(abs, bins.expected[idx] - Float64.(reference[idx, 6])) / upper_sem < 6
            end
        end
    end
    @test diagnostic_table(conditional; table = :fit_health_status) == (; status = ["PASS"], n = [1])
    @test diagnostic_table(conditional; table = :check_gllvmTMB).component == ["convergence_status"]
    write(joinpath(dir, "poisson-rootogram.svg"), repr(MIME"image/svg+xml"(), conditional))
end
