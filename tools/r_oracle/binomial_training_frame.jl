using DelimitedFiles, GLLVModels, Test
using Distributions: Binomial, logpdf
import StatsModels
using StatsModels: coefnames, modelmatrix, nobs

function read_fixture(root, name)
    values, header = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return values, Tuple(Symbol.(vec(header)))
end

function counts_table(root, name)
    values, names = read_fixture(root, name)
    columns = map(enumerate(names)) do (j, key)
        key === :response && return string.(values[:, j])
        return map(x -> x == "NA" ? missing : Int(x), values[:, j])
    end
    return NamedTuple{names}(Tuple(columns))
end

function fit_fixture(table, grouped, wide, policy, rank; total = false)
    options = (; family = Binomial(), unit = :unit, keep_data = true,
                 missing = miss_control(response = policy))
    if wide
        outcome = grouped ? :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af))) :
                            :(responses(c, b, a))
        rhs = rank == 0 ? 1 : :(1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(Expr(:call, :~, outcome, rhs), table; options...)
    end
    formula = if total
        :(cbind(value, trials - value) ~ 1)
    elseif grouped
        :(cbind(value, failure) ~ 1)
    else
        @formula(value ~ 1)
    end
    return gllvm(formula, table; response = :response, K = rank, options...)
end

@testset "Binomial fitted training frame and design" begin
    root = only(ARGS)
    for grouped in (true, false), wide in (true, false),
        (rank, policy) in ((0, "include"), (0, "drop"), (1, "include")), total in (false, true)

        rank > 0 && !grouped && continue
        total && !(grouped && !wide && rank == 0 && policy == "include") && continue
        layout = wide ? "wide" : "long"
        family_prefix = grouped ? "" : "bernoulli-"
        design_suffix = total ? "-total-" : rank == 1 ? "-rank-one-" : "-"
        prefix = family_prefix * layout * design_suffix * policy
        @testset "$prefix" begin
            data = counts_table(root, family_prefix * layout)
            total && (data = merge(data, (; trials = data.value .+ data.failure)))
            fit = fit_fixture(data, grouped, wide, policy, rank; total)
            expected, _ = read_fixture(root, "$prefix-frame")
            expected_design, design_names = read_fixture(root, "$prefix-matrix")
            expected_fit, _ = read_fixture(root, "$prefix-fit")
            frame_names = Tuple(Symbol.(readlines(joinpath(root, "$prefix-frame-names.txt"))))
            expected_terms = readlines(joinpath(root, "$prefix-terms.txt"))

            frame = modelframe(fit)
            r_frame = modelframe(fit; format = :r_table)
            design = modelmatrix(fit)
            native_terms = terms(fit)
            r_terms = terms(fit; format = :r_table)
            labels = string.(frame.response)
            successes = Int.(expected[:, 4])
            failures = Int.(expected[:, 5])
            order = wide ? ["c", "b", "a"] : ["a", "b", "c"]
            ll = loglikelihood(fit)

            @test fit.fit.converged && expected_fit[1, 3] == "converged"
            @test ll ≈ expected_fit[1, 1] atol=3e-6 rtol=0
            @test size(design, 1) == nobs(fit) == expected_fit[1, 2] == length(labels)
            @test design == Float64.(expected_design)
            @test coefnames(fit) == order
            @test collect(string.(design_names)) == string.(frame_names[2], order)
            @test keys(r_frame) == frame_names
            @test labels == string.(last(r_frame)) == string.(expected[:, 3])
            @test first(frame) == successes
            @test string.(StatsModels.termvars(r_terms)) == expected_terms[1:(grouped ? 3 : 2)]
            @test StatsModels.omitsintercept(r_terms) && expected_terms[grouped ? 4 : 3] == "0"
            @test Tuple(StatsModels.termvars(native_terms)) == keys(frame)

            if grouped
                native_names = wide ? (:successes, :failures, :response) :
                               total ? (:value, :trials, :response) : (:value, :failure, :response)
                @test keys(frame) == native_names
                @test frame[2] == (total ? successes .+ failures : failures)
                if total
                    @test native_terms.lhs.exorig == :(cbind(value, trials - value))
                    @test r_terms.lhs.exorig == native_terms.lhs.exorig
                end
                @test first(r_frame) == hcat(successes, failures)
                @test all(>(0), successes .+ failures)
                @test any(==(0), successes) && any(==(0), failures)
            else
                @test keys(frame) == (:value, :response)
                @test first(r_frame) == successes
                @test all(==(1), successes .+ failures)
            end
            if rank == 0
                expected_ll = sum(eachindex(order)) do j
                    rows = labels .== order[j]
                    measured = successes[rows]
                    trials = measured .+ failures[rows]
                    probability = sum(measured) / sum(trials)
                    return sum(logpdf.(Binomial.(trials, probability), measured))
                end
                @test ll ≈ expected_ll atol=1e-9 rtol=0
            end
            first(frame)[1] = -1
            first(r_frame)[1] = -2
            design[1, :] .= -1
            @test first(modelframe(fit))[1] == successes[1]
            @test first(modelframe(fit; format = :r_table))[1] == successes[1]
            @test modelmatrix(fit)[1, :] == expected_design[1, :]
        end
    end

    @testset "zero trials retain the existing layout rules" begin
        wide = counts_table(root, "wide")
        clean = fit_fixture(wide, true, true, "include", 0)
        @test nobs(clean) == 353
        unit = findfirst(==(16), wide.unit)
        wide.a[unit] = wide.af[unit] = 0
        zero = fit_fixture(wide, true, true, "include", 0)
        @test nobs(zero) == length(first(modelframe(zero))) == size(modelmatrix(zero), 1) == 352
        @test all(>(0), modelframe(zero).successes .+ modelframe(zero).failures)

        long = counts_table(root, "long")
        row = findfirst(i -> long.unit[i] == 16 && long.response[i] == "a", eachindex(long.unit))
        long.value[row] = long.failure[row] = 0
        @test_throws ArgumentError fit_fixture(long, true, false, "include", 0)
    end
end
