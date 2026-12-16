using GLLVModels, LinearAlgebra, Test

@testset "Internal two-source COM-Poisson rank likelihood" begin
    G = GLLVModels
    data = [1 2 0; 3 0 1; 0 1 2; 2 1 3; 1 0 0; 4 2 1; 2 1 1; 1 3 2;
            3 0 2; 2 2 3; 0 3 0; 3 2 2; 4 1 0; 2 4 1; 1 2 0; 2 3 4]
    Y = Matrix{Union{Missing,Float64}}(permutedims(data))
    Y[2, 2] = Y[3, 13] = missing
    ids = repeat(1:8; inner=2)
    site_groups = ["site-$id" for id in ids]
    K = [0.55^abs(i - j) for i in 1:8, j in 1:8]
    sources = [SourceCovariance(K; groups=ids, name=:evolution, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 8, 8); groups=ids, name=:individual, mode=:indep)]
    beta = [0.31, 0.23, 0.10]
    zero = [beta; zeros(6); log(1.35)]
    direct = sum(G.compoisson_logpdf(Y[t, i], beta[t], 1.35)
                 for t in 1:3 for i in axes(Y, 2) if !ismissing(Y[t, i]))
    point = G._structured_compoisson_rank_point(Y, sources, zero; site_groups)
    @test point.measured == 46
    @test point.support_rank == 0
    @test point.value ≈ direct atol=1e-10 rtol=0

    interior = [beta; 0.15; 0.23; 0.18; 0.13; 0.20; 0.16; log(0.8)]
    point = G._structured_compoisson_rank_point(Y, sources, interior; site_groups)
    @test point.value ≈ -79.2750933727193 atol=1e-8 rtol=0
    @test point.support_rank == 24
    @test point.mode_gradient < 1e-6
    @test point.normalization_gap < 1e-8
    @test point.tail_bound < 1e-11

    latent_sources = G._structured_candidate_sources(sources, (evolution=1, individual=0))
    singular = [beta; 0.15; 0.0; 0.18; 0.30; 0.0; 0.20; 0.13; 0.0; 0.16; log(1.35)]
    point = G._structured_compoisson_rank_point(Y, latent_sources, singular; site_groups)
    @test point.value ≈ -80.4506357010964 atol=1e-8 rtol=0
    @test point.support_rank == 16
    @test point.measured == 46
    measured = .!ismissing.(Y)
    placeholders = coalesce.(Y, NaN)
    changed = copy(placeholders)
    changed[2, 1] += 2
    scored = G._structured_compoisson_rank_point(changed, latent_sources, singular; site_groups, mask=measured)
    scalar_delta = G.compoisson_logpdf(changed[2, 1], beta[2], 1.35) -
                   G.compoisson_logpdf(placeholders[2, 1], beta[2], 1.35)
    @test scored.value - point.value ≈ scalar_delta atol=1e-8 rtol=0
    @test point.value == G._structured_compoisson_rank_point(placeholders, latent_sources, singular;
                                                            site_groups, mask=measured).value

    negative_variance = copy(zero)
    negative_variance[4] = -1e-4
    @test_throws DomainError G._structured_compoisson_rank_point(Y, sources, negative_variance; site_groups)
    @test_throws ArgumentError G._structured_compoisson_rank_point(Y, sources, zero; site_groups, mask=trues(size(Y)))
    @test_throws DimensionMismatch G._structured_compoisson_rank_point(Y, sources, zero;
                                                                      site_groups, mask=trues(2, 2))
    bad_groups = copy(site_groups)
    bad_groups[2] = "not-its-group"
    @test_throws ArgumentError G._structured_compoisson_rank_point(Y, sources, zero; site_groups=bad_groups)
    @test_throws ArgumentError G._structured_compoisson_rank_cv_point(Y, sources, collect(2:16); site_groups, iterations=0)
    @test_throws ArgumentError G.select_lv(Y, sources; site_groups, ranks=(evolution=[0], individual=[0]),
                                            family=:compoisson, criterion=:blocked_cv)
end

# Opt in to the exact external fixture for the package-level trained check.
if haskey(ENV, "GLLVM_COMPOISSON_CLADE_FIXTURE")
    @testset "Internal trained COM-Poisson clade fold" begin
        G = GLLVModels
        fixture = ENV["GLLVM_COMPOISSON_CLADE_FIXTURE"]
        table(name) = split.(readlines(joinpath(fixture, name)), ',')
        observations = table("responses.csv")[2:end]
        parameters = reduce(vcat, permutedims.(map(x -> parse.(Float64, x), table("parameters.csv")[2:end])))
        kernels = reduce(vcat, permutedims.(map(x -> parse.(Float64, x), table("kernel-left.csv"))))
        Y = Matrix{Union{Missing,Float64}}(undef, 3, length(observations))
        ids = Int[]
        folds = Int[]
        for (i, row) in enumerate(observations)
            push!(ids, parse(Int, row[1]))
            push!(folds, parse(Int, row[2]))
            for t in 1:3
                Y[t, i] = row[3 + t] == "NA" ? missing : parse(Float64, row[3 + t])
            end
        end
        site_groups = ["clade-$i" for i in ids]
        sources = [SourceCovariance(kernels; groups=ids, name=:phy, mode=:indep),
                   SourceCovariance(Matrix{Float64}(I, 64, 64); groups=ids, name=:tip, rank=1, unique=true)]
        training = findall(!=(1), folds)
        fit_start = (; variance_start=(parameters[:, 3], parameters[:, 4]),
                       loading_start=(Float64[], parameters[:, 6]))
        point = G._structured_compoisson_rank_cv_point(Y, sources, training; site_groups, fit_start...)
        @test point.fit.converged
        @test point.fit.active_variances == [:tip => 1]
        @test point.fit.parameters[7] == 0.0
        @test point.n_train == G.nobs(point.fit) == 858
        @test point.n_held == 286
        @test G.dof(point.fit) == 13
        @test point.training_loglik ≈ -1253.1919441913244 atol=1e-8 rtol=0
        @test point.held_score ≈ -438.11871514543896 atol=1e-7 rtol=0
        @test point.fit.gradient_norm < 1e-5
        @test point.fit.free_information_min > 0
        @test only(point.fit.optimizer_diagnostics).raw.gradient_converged
        @show point.n_train point.n_held point.fit.ν point.fit.active_variances point.training_loglik point.held_score
        @show point.fit.gradient_norm point.fit.free_information_min only(point.fit.optimizer_diagnostics)
    end
end
