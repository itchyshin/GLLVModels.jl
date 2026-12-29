using GLLVModels, DelimitedFiles, LinearAlgebra, Test
const G = GLLVModels
include("compoisson_finite_audit.jl")

root = only(ARGS)
read_ref(name) = first(readdlm(joinpath(root, "$name.tsv"), '\t', Any; header=true))
raw = read_ref("input")
data = (; unit=String.(raw[:, 1]), count_a=Int.(raw[:, 2]),
         count_b=[value == "NA" ? missing : Int(value) for value in raw[:, 3]])
units = unique(data.unit)
n = length(units)
folds = repeat(repeat([1, 2]; outer=n ÷ 2); inner=3)
K = [0.45^abs(i - j) for i in 1:n, j in 1:n]
K2 = [0.2^abs(i - j) for i in 1:n, j in 1:n]
I12 = Matrix{Float64}(I, n, n)
family = COMPoisson()
env = (; K, K2, I12)
formula = :(responses(count_a, count_b) ~ 1 +
            kernel_latent(unit, K=K, unique=true, name="phy") +
            kernel_latent(unit, K=I12, unique=true, name="tip"))

function compare_selection(selection, fit, name)
    @test selection.complete && !selection.provisional
    ref = read_ref("$name-refit")
    estimates = read_ref("$name-coef")
    rows = only(selection.attempts).folds
    expected = read_ref("$name-folds")
    # The number of rank columns changes when the first source is fixed.
    score_column = size(expected, 2) - 5
    @test getproperty.(rows, :fold) == expected[:, score_column - 1]
    @test getproperty.(rows, :log_score) ≈ Float64.(expected[:, score_column]) atol=2e-7 rtol=0
    for (field, offset) in ((:n_train, 2), (:n_held, 3), (:groups_train, 4), (:groups_held, 5))
        @test getproperty.(rows, field) == expected[:, score_column + offset]
    end
    @test only(selection.attempts).blocked_cv ≈ ref[3] atol=2e-7 rtol=0
    error = abs(G.loglikelihood(fit) - ref[1])
    println("$name: refit likelihood gap $error over $(G.nobs(fit)) counts")
    @test error < 2e-7
    @test G.nobs(fit) == ref[2]
    @test G.StatsAPI.coefnames(fit) == estimates[:, 1]
    @test G.coef(fit) ≈ Float64.(estimates[:, 2]) atol=2e-5 rtol=0
    @test G.coef(fit)["count_b"] == G.coef(fit)[2]
    @test ismissing(G.dof(fit)) && ismissing(G.aic(fit)) && ismissing(G.bic(fit))
end

@testset "COM-Poisson formula API against pinned R" begin
    ranks = (; phy=0, tip=0)
    fit = gllvm(formula, data; family, unit=:unit, rank_candidates=ranks,
                rank_criterion=:blocked_cv, rank_folds=folds, kernel_env=env)
    compare_selection(fit.select_lv, fit, "identity")

    # Exercise source labels and legacy wide spelling independently of the shortcut.
    permutation = reverse(1:n)
    legacy = :(traits(count_a, count_b) ~
               kernel_latent(unit, K=K, unique=true, name="phy") +
               kernel_latent(unit, K=I12, unique=true, name="tip"))
    selected = select_lv(legacy, data; family, unit="unit", ranks, criterion="blocked_cv", folds,
                         kernel_env=(; K=K[permutation, permutation], I12),
                         kernel_labels=(; phy=units[permutation], tip=units))
    compare_selection(selected, selected.best.fit, "identity")
    @test selected.best.ranks == ranks

    alt = :(responses(count_a, count_b) ~ 1 +
            (kernel_indep(unit, K=K, name="phy") +
             kernel_latent(unit, K=K2, unique=true, name="tip")))
    both = select_lv(alt, data; family, unit=:unit, ranks=([0],), criterion=:blocked_cv,
                     folds, kernel_env=env)
    compare_selection(both, both.best.fit, "two-kernels")
    @test only(both.attempts).ranks == (; tip=0)
    keep = findall(i -> i == 1 || data.unit[i] != data.unit[i - 1], eachindex(data.unit))
    single = select_lv(alt, map(x -> x[keep], data); family, unit=:unit, ranks=(; tip=0),
                       criterion=:blocked_cv, folds=folds[keep], kernel_env=env)
    # The second R fold estimates log rates above Julia's audited clamp.
    # Keep the successful fold and the incomplete status independently visible.
    single_rows = only(single.attempts).folds
    @test single.best === nothing && !single.complete
    @test single_rows[1].log_score ≈ read_ref("single-row-folds")[1, 3] atol=2e-7 rtol=0
    @test ismissing(single_rows[2].log_score) && occursin("gradient", single_rows[2].message)
    unreplicated = map(x -> x[keep], data)
    observed = permutedims(hcat(unreplicated.count_a, unreplicated.count_b))
    sources = [SourceCovariance(matrix; groups=1:n, name, mode=:indep)
               for (name, matrix) in ((:phy, K), (:tip, K2))]
    raw_parameters = read_ref("single-row-parameters")
    parameters = Float64.(raw_parameters[[1, 2, 4, 5, 6, 7, 3], 2])
    point = G._structured_compoisson_rank_point(observed, sources, parameters; site_groups=units)
    @test point.measured == read_ref("single-row-refit")[2]
    @test point.value ≈ read_ref("single-row-refit")[1] atol=2e-7 rtol=0

    high_rate = Float64.(read_ref("single-row-fold-2-parameters")[[1, 2, 4, 5, 6, 7, 3], 2])
    training = findall(!=(2), folds[keep])
    training_sources = G._structured_training_sources(sources, training)
    @test_throws DomainError G._structured_compoisson_rank_point(observed[:, training],
        training_sources, high_rate; site_groups=units[training])
    train = _compoisson_finite_rank_audit(observed[:, training], training_sources,
        high_rate; site_groups=units[training])
    joint = _compoisson_finite_rank_audit(observed, sources, high_rate; site_groups=units)
    println("High-rate training and held-score gaps: ",
        abs(train.value - read_ref("single-row-fold-2-training")[1]), ", ",
        abs(joint.value - train.value - read_ref("single-row-folds")[2, 3]))
    @test train.value ≈ read_ref("single-row-fold-2-training")[1] atol=2e-7 rtol=0
    @test joint.value - train.value ≈ read_ref("single-row-folds")[2, 3] atol=2e-7 rtol=0
    @test train.measured == read_ref("single-row-folds")[2, 5]
    @test joint.measured - train.measured == read_ref("single-row-folds")[2, 6]
    @test first(train.predictor_range) > G._ETA_CLAMP
    @test max(train.tail_bound, joint.tail_bound) <= 1e-11
    @test max(train.normalization_gap, joint.normalization_gap) <= 1e-8
    @test max(train.mode_gradient, joint.mode_gradient) <= 1e-7

    defaults = (; family, unit=:unit, ranks, criterion=:blocked_cv, folds, kernel_env=env)
    for overrides in ((; criterion=:aic), (; folds=nothing), (; folds=[2; folds[2:end]]),
                      (; ranks=(; phy=[0, 0])), (; ranks=(; phy=2)), (; unit=:count_a),
                      (; kernel_labels=(; typo=units)))
        @test_throws ArgumentError select_lv(formula, data; merge(defaults, overrides)...)
    end
    @test_throws ArgumentError select_lv(alt, data; defaults...)
    @test_throws ArgumentError gllvm(formula, data; family)
    @test_throws ArgumentError gllvm(formula, data; family, rank_candidates=ranks,
        rank_criterion=:blocked_cv, rank_folds=folds, kernel_env=env, weights=ones(length(folds)))
end
