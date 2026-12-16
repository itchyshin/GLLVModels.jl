using GLLVModels, LinearAlgebra, Logging, Test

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

@testset "Named COM-Poisson blocked selector guards and shortcut" begin
    G = GLLVModels
    Y = Matrix{Union{Missing,Int}}([1 3 0 2 1 4 2 1 3 2 0 3 4 2 1 2;
                                  2 1 1 1 0 2 1 3 0 2 3 2 1 4 2 3;
                                  0 1 2 3 0 1 1 2 2 3 0 2 1 1 0 4])
    Y[2, 2] = Y[3, 13] = missing
    ids = repeat(1:8; inner=2)
    site_groups = ["site-$i" for i in ids]
    folds = repeat([:one, :two]; inner=8)
    K = [0.55^abs(i - j) for i in 1:8, j in 1:8]
    sources = [SourceCovariance(K; groups=ids, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 8, 8); groups=ids, name=:tip, mode=:indep)]
    family = COMPoisson()
    ranks = (tip=[0], phy=[0])
    args = (; family, ranks, criterion=:blocked_cv, site_groups, folds, iterations=0)
    penalty_options = ((; criterion=:aic), (; criterion=:bic), (; criterion=:bic_sites), (; X=zeros(length(Y), 1)),
                       (; coefficient_names=["mean"]), (; N=ones(size(Y))), (; sigma_eps_fixed=1),
                       (; link=G.LogitLink()), (; optimizer=G.Optim.BFGS()), (; predictor=:shared),
                       (; power=1.3), (; power_group=ids), (; site_groups=nothing), (; folds=nothing),
                       (; ranks=(phy=[2], tip=[0])))
    for override in penalty_options
        opts = merge(args, override)
        @test_throws ArgumentError select_lv(Y, sources; opts...)
    end
    @test_throws ArgumentError fit_gllvm(Y, sources; merge(args, (; criterion=:bic))...)
    split = copy(folds)
    split[2] = :two
    @test_throws ArgumentError select_lv(Y, sources; merge(args, (; folds=split))...)
    @test_throws ArgumentError select_lv(Y, sources; args..., mask=trues(size(Y)))
    @test_throws ArgumentError select_lv(Y, sources; args..., mask=ones(Int, size(Y)))
    tied = [SourceCovariance(source.covariance, source.projection;
                             source.name, mode=:indep, common=true) for source in sources]
    @test_throws ArgumentError select_lv(Y, tied; args...)
    bad = copy(Y)
    bad[1, 16] = -1
    @test_throws ArgumentError select_lv(bad, sources; args...)

    unsuccessful = select_lv(Y, sources; args..., link=G.LogLink())
    @test unsuccessful.criterion === :blocked_cv
    @test !unsuccessful.complete && !unsuccessful.provisional
    @test unsuccessful.best === nothing
    @test unsuccessful.observation_mask == .!ismissing.(Y)
    candidate = only(unsuccessful.attempts)
    @test candidate.ranks == (phy=0, tip=0)
    @test candidate.status === :incomplete && ismissing(candidate.blocked_cv)
    @test getproperty.(candidate.folds, :fold) == folds[[1, end]]
    @test getproperty.(candidate.folds, :n_train) == [23, 23]
    @test getproperty.(candidate.folds, :n_held) == [23, 23]
    @test getproperty.(candidate.folds, :groups_train) == [4, 4]
    @test getproperty.(candidate.folds, :groups_held) == [4, 4]
    @test all(row -> ismissing(row.log_score) && occursin("gradient tolerance", row.message), candidate.folds)

    logger = Test.TestLogger()
    fallback = Logging.with_logger(logger) do
        fit_gllvm(coalesce.(Y, NaN), sources; args..., mask=.!ismissing.(Y))
    end
    @test fallback === nothing
    message = only(filter(row -> occursin("no eligible structured rank combination", string(row.message)), logger.logs))
    delegated = Dict(message.kwargs)[:selection]
    @test isequal(delegated.attempts, unsuccessful.attempts)
    @test delegated.criterion === :blocked_cv && delegated.best === nothing
    @test delegated.observation_mask == unsuccessful.observation_mask
end

@testset "COM-Poisson stopped Optim refinement guard" begin
    G = GLLVModels
    clean = (; x_converged=false, f_converged=false, g_converged=false,
        f_limit_reached=false, g_limit_reached=false, h_limit_reached=false, time_limit=false,
        callback=false, f_increased=false, ls_failed=false, iterations=false)
    x_stop = merge(clean, (; x_converged=true))
    f_stop = merge(clean, (; f_converged=true))
    iteration_stop = merge(clean, (; iterations=true))
    defaults = (; g_tol=2e-6, initial_loss=1275.0, terminal_loss=1250.0,
        reported_loss=1250.0, reported_norm=2.8e-6, packed_norm=3.5e-6)
    function accepts(code, flags; iterations=23, kwargs...)
        return G._compoisson_rank_can_refine_stop(code, flags, iterations; merge(defaults, (; kwargs...))...)
    end
    @test accepts("NoXChange", x_stop)
    @test accepts("NoObjectiveChange", f_stop)
    @test accepts("Iterations", iteration_stop; iterations=110)
    reordered = NamedTuple{reverse(keys(x_stop))}(reverse(values(x_stop)))
    @test accepts("NoXChange", reordered)
    @test !accepts("NoXChange", merge(x_stop, (; unknown_future_stop=true)))
    @test !accepts("NoXChange", merge(x_stop, (; unknown_future_stop=false)))
    incomplete = filter(!=(:g_converged), keys(x_stop))
    @test !accepts("NoXChange", NamedTuple{incomplete}(map(key -> x_stop[key], incomplete)))
    @test !accepts("NoXChange", merge(x_stop, (; g_converged=0)))
    @test !accepts("NoXChange", merge(x_stop, (; g_converged=1)))
    @test !accepts("Iterations", iteration_stop; iterations=0)
    @test !accepts("NoXChange", f_stop)
    @test !accepts("SmallObjectiveChange", f_stop)
    @test !accepts("NoObjectiveChange", nothing)
    @test !accepts("Iterations", (; iterations=true, time_limit=false); iterations=110)
    for field in (:time_limit, :f_limit_reached, :g_limit_reached, :h_limit_reached,
                  :callback, :f_increased, :ls_failed)
        rejected = merge(iteration_stop, NamedTuple{(field,)}((true,)))
        @test !accepts("Iterations", rejected; iterations=110)
    end
    @test !accepts("FailedLinesearch", merge(x_stop, (; ls_failed=true)))
    @test !accepts("Time", merge(x_stop, (; time_limit=true)))
    @test !accepts("NoXChange", x_stop; initial_loss=1249.0)
    @test !accepts("NoXChange", x_stop; reported_loss=1250.01)
    @test !accepts("NoXChange", x_stop; terminal_loss=Inf)
    @test !accepts("NoXChange", x_stop; reported_norm=NaN)
    @test !accepts("NoXChange", x_stop; packed_norm=Inf)
    @test !accepts("NoXChange", x_stop; reported_norm=-1e-6)
    @test accepts("NoXChange", x_stop; reported_norm=4e-6, packed_norm=4e-6)
    @test !accepts("NoXChange", x_stop; g_tol=1e-3, packed_norm=4.01e-6)
    @test !accepts("NoXChange", x_stop; g_tol=1e-3, reported_norm=4.01e-6)
    @test !accepts("NoXChange", x_stop; g_tol=1e-6, packed_norm=2.01e-6)
    @test accepts("NoXChange", x_stop; g_tol=1e-6, packed_norm=2e-6, reported_norm=2e-6)
end

@testset "Internal COM-Poisson fitted-object IC guards" begin
    G = GLLVModels
    β = [0.1, 0.2, 0.3]
    ν = 1.2
    covariances = [Matrix(Diagonal([0.3, 0.5, 0.8])), Matrix(Diagonal([0.0, 0.25, 0.4]))]
    parameters = [β; 0.3; 0.5; 0.8; 0.0; 0.25; 0.4; log(ν)]
    fit = G._COMPoissonRankSourcesFit(β, ν, covariances, parameters, [:tip => 1], -70.0,
                                      46, true, 0.0, 1.0, 1, NamedTuple[])

    @test G.coef(fit) == β
    @test G.nobs(fit) == 46
    @test G.loglikelihood(fit) == -70.0
    @test G.dof(fit) == length(parameters) == 10
    @test G.aic === G.StatsAPI.aic
    @test G.bic === G.StatsAPI.bic
    for (criterion, accessor) in (("AIC", G.StatsAPI.aic), ("AICc", G.StatsAPI.aicc), ("BIC", G.StatsAPI.bic),
                                  ("AIC", G.aic), ("BIC", G.bic))
        result = try
            accessor(fit)
        catch err
            err
        end
        @test result isa ArgumentError
        @test result isa ArgumentError && occursin(criterion, result.msg) &&
              occursin("criterion=:blocked_cv", result.msg)
    end

    ordinary = G.LaplaceRankSourcesFit([0.1], [Matrix(Diagonal([0.2]))], [0.1, 0.2], -12.0, 46,
                                       true, 0.0, 1, NamedTuple[], Float64[], Float64[])
    @test G.aic(ordinary) == 28.0
    @test G.StatsAPI.aicc(ordinary) ≈ 28.0 + 12 / 43
    @test G.bic(ordinary) ≈ 24.0 + 2log(46)
end
