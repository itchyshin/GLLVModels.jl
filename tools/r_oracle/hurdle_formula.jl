using DelimitedFiles, GLLVModels, LinearAlgebra, Logging, Test
const G = GLLVModels

function hurdle_data(out, name)
    raw, names = readdlm(joinpath(out, name * "-data.tsv"), '\t'; header=true)
    responses = Tuple(Symbol.(vec(names)[2:end]))
    cols = map(col -> map(x -> x == "NA" ? missing : Float64(x), col), eachcol(raw[:, 2:end]))
    data = (; unit=String.(raw[:, 1]), NamedTuple{responses}(Tuple(cols))...)
    kernel, _ = readdlm(joinpath(out, name * "-kernel.tsv"), '\t'; header=true)
    return (; data, responses, kernel=Float64.(kernel[:, 2:end]), labels=String.(kernel[:, 1]))
end

ref(out, file) = first(readdlm(joinpath(out, file * ".tsv"), '\t'; header=true))

function hurdle_formula(responses; lhs=:responses)
    rhs = :(1 + phylo_latent(0 + response | unit, vcv=K, unique=true) +
                latent(0 + response | unit, unique=true))
    return Expr(:call, :~, Expr(:call, lhs, responses...), rhs)
end

function check_fit(fit, reference, occurrence, responses; atol)
    @test loglikelihood(fit) ≈ reference[1] atol=atol rtol=0
    @test dof(fit) == reference[2]
    @test nobs(fit) == reference[3]
    @test G.StatsAPI.aic(fit) ≈ reference[4] atol=2atol rtol=0
    @test G.StatsAPI.bic(fit) ≈ reference[5] atol=2atol rtol=0
    @test fit.response_names == string.(collect(responses)) == occurrence[:, 1]
    @test fit.fit.occurrence_logits ≈ Float64.(occurrence[:, 5]) atol=1e-12 rtol=0
    @test fit.fit.occurrence_loglik ≈ sum(Float64.(occurrence[:, 6])) atol=1e-10 rtol=0
end

function check_hurdle_report(fit, out, case)
    report = G.family(fit)
    labels = ref(out, case * "-family")
    r_family = labels[:, 1]
    @test report.family == (all(==(first(r_family)), r_family) ? first(r_family) : r_family)
    @test report.link == labels[:, 2]
    delta = joinpath(out, case * "-delta.tsv")
    if isfile(delta)
        expected = ref(out, case * "-delta")
        @test report.delta == (expected[1] == "TRUE")
        @test report.clean_name == expected[2]
    else
        @test keys(report) == (:family, :link)
    end
    expected = strip.(readlines(joinpath(out, case * "-display.txt")))
    @test strip.(split(sprint(show, MIME"text/plain"(), fit), '\n')) == expected
    @test strip.(split(sprint(print, fit), '\n')) == expected
end

@testset "Named hurdle formulas against pinned R" begin
    out = only(ARGS)
    ranks = (; phy=0, tip=0)
    @test hurdle_poisson() isa HurdlePoisson
    @test hurdle_nbinom2() isa HurdleNB
    for (name, family, tolerance) in (("poisson", hurdle_poisson(), 1e-7),
                                     ("nb2", hurdle_nbinom2(), 1e-7),
                                     ("beta", BetaHurdle(), 1e-7))
        @testset "$name full-data ranks" begin
            input = hurdle_data(out, name)
            formula = hurdle_formula(input.responses)
            opts = (; unit=:unit, cluster=:unit, family, kernel_env=(; K=input.kernel))
            fit = if name == "poisson"
                @test_logs min_level=Logging.Info gllvm(formula, input.data;
                    opts..., rank_candidates=ranks, rank_criterion=:bic, silent=true)
            else
                gllvm(formula, input.data; opts..., rank_candidates=ranks, rank_criterion=:bic)
            end
            compare = ref(out, name * "-bic-fit")
            occurrence = ref(out, name * "-bic-occurrence")
            check_fit(fit, compare, occurrence, input.responses; atol=tolerance)
            @test fit.select_lv.best.ranks == ranks
            @test fit.select_lv.complete
            row = only(fit.select_lv.attempts)
            @test row.bic_sites ≈ ref(out, name * "-bic-attempts")[1, 10] atol=2tolerance rtol=0
            @test row.nobs == sum(Float64.(occurrence[:, 2]))
            positive_fit = G._hurdle_positive_fit(fit.fit)
            @test nobs(positive_fit) == sum(Float64.(occurrence[:, 3]))
            check_hurdle_report(fit, out, name * "-bic")
        end
    end

    input = hurdle_data(out, "poisson")
    formula = hurdle_formula(input.responses; lhs=:traits)
    opts = (; unit="unit", cluster="unit", family=hurdle_poisson(),
            kernel_env=(; K=input.kernel))
    order = reverse(eachindex(input.labels))
    folds = Int.(vec(ref(out, "poisson-input-folds")))
    selected = select_lv(formula, input.data; opts..., ranks, criterion="blocked_cv", folds,
        kernel_env=(; K=input.kernel[order, order]), kernel_labels=input.labels[order])
    @test selected.complete
    @test selected.best.ranks == ranks
    fold_rows = only(selected.attempts).folds
    fold_ref = ref(out, "poisson-blocked_cv-folds")
    @test getproperty.(fold_rows, :log_score) ≈ Float64.(fold_ref[:, 4]) atol=2e-6 rtol=0
    for (key, idx) in ((:n_train, 6), (:n_held, 7), (:groups_train, 8), (:groups_held, 9),
                       (:positive_train, 10), (:positive_held, 11))
        @test getproperty.(fold_rows, key) == Int.(fold_ref[:, idx])
    end
    check_fit(selected.best.fit, ref(out, "poisson-blocked_cv-fit"),
        ref(out, "poisson-blocked_cv-occurrence"), input.responses; atol=1e-7)
    check_hurdle_report(selected.best.fit, out, "poisson-blocked_cv")

    coverage = hurdle_data(out, "poisson-coverage")
    coverage_fit = gllvm(hurdle_formula(coverage.responses), coverage.data;
        unit = :unit, cluster = :unit, family = hurdle_poisson(),
        kernel_env = (; K = coverage.kernel), rank_candidates = ranks, rank_criterion = :bic,
        silent = true)
    @test coverage_fit.n_groups == 19
    @test all(iszero, coverage.data.a[coverage.data.unit .== "u01"])
    @test all(ismissing, coverage.data.a[coverage.data.unit .== "u02"])
    check_hurdle_report(coverage_fit, out, "poisson-coverage-bic")
    for override in ((; cluster=nothing), (; cluster=:wrong), (; criterion=:aicc),
                     (; criterion=:blocked_cv), (; kernel_env=(; K=Matrix{Float64}(I,size(input.kernel)...))),
                     (; kernel_labels=fill("duplicate", length(input.labels))))
        @test_throws ArgumentError select_lv(formula, input.data; opts..., ranks, override...)
    end
    @test_throws ArgumentError gllvm(formula, input.data; opts..., rank_candidates=ranks)
    @test_throws ArgumentError gllvm(formula, input.data; opts..., rank_candidates=ranks,
        rank_criterion=:bic, weights=ones(length(input.data.unit)))

    # Julia's selector preserves failed-fold records instead of returning a fit.
    empty_a = map(eachindex(folds)) do i
        folds[i] == 1 && !ismissing(input.data.a[i]) ? 0.0 : input.data.a[i]
    end
    incomplete = select_lv(formula, merge(input.data, (; a=empty_a));
                           opts..., ranks, criterion=:blocked_cv, folds)
    @test !incomplete.complete
    @test incomplete.best === nothing
    @test ismissing(only(incomplete.attempts).folds[2].log_score)
end
