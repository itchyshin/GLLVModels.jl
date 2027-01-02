module TestW18AFixedCoeffOptimizerDestBGuards

using Test, GLLVModels, LinearAlgebra, SparseArrays, Random
import ForwardDiff
import Optim

const G = GLLVModels

function grouped_fixture()
    Y = reshape([1.0, 2.0, 1.5, 2.5], 1, :)
    term = G.GroupingTerm(:unit; mode = :indep, common = true)
    incidence = sparse(collect(1:4), [1, 1, 2, 2], ones(4), 4, 2)
    return G.GroupedGaussianFit([1.75], 0.5, [reshape([0.25], 1, 1)], [term],
        [1.75, log(0.5), log(0.5)], -5.0, false, Inf, 0.1, false, 4,
        :not_converged, ones(4, 1), Union{String,Symbol}["trait1"],
        ["trait1", "unit.log_sd_common", "log_sigma_eps"], size(Y), Y, [incidence])
end

function precision_fixture()
    Y = [1.0 2.0; 3.0 4.0]
    D = [1.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 1.0]
    phy = G.PrecisionPhy(G.random_balanced_tree(2; branch_length = 0.5))
    return G.PrecisionMultivariateFit([1.0, 2.0], reshape([0.4, 0.2], 2, 1),
        [0.1, 0.2], [0.3, 0.4], :explicitunique, 1, phy, [1, 2], zeros(7),
        -6.0, false, Inf, 0.1, false, 3.0, 4, :not_converged, Y, D, size(Y),
        Union{String,Symbol}["trait1", "trait2"])
end

@testset "W18A fixed coefficients, optimizer receipts and Destination-B guards" begin
    @testset "Positional constraint selectors" begin
        mask(fixed, q = 3) = G._fixed_zero_mask(fixed, q, "β_fixed")
        @test mask(nothing) == falses(3)
        @test mask(nothing, 0) isa BitVector
        @test isempty(mask(Int[], 0))
        @test mask([1, 3], Int32(3)) == Bool[1, 0, 1]
        @test mask([1, 1, 3]) == Bool[1, 0, 1]
        @test mask([1.0, 0.0, 1.0]) == Bool[1, 0, 1]
        @test mask([2.0]) == Bool[0, 1, 0]
        @test mask(Bool[0, 1, 0]) == Bool[0, 1, 0]
        @test mask(Dict{Any,Any}(1 => 0, "3" => -0.0)) == Bool[1, 0, 1]
        @test mask(Dict(Symbol("2") => 0)) == Bool[0, 1, 0]
        @test mask(Dict("1" => 0, "01" => 0)) == Bool[1, 0, 0]
        for q in (true, false, -1, big(typemax(Int)) + 1)
            @test_throws ArgumentError mask(nothing, q)
            @test_throws ArgumentError G._pars_fixed_mask((;), :fixed, q)
            @test_throws ArgumentError G._pars_fixed_mask((fixed = Bool[],), :fixed, q)
        end
        @test G._pars_fixed_mask((fixed = [0, 1],), :fixed, 2) == Bool[0, 1]
        @test isempty(G._pars_fixed_mask((;), :fixed, 0))
        @test_throws ArgumentError G._pars_fixed_mask((fixed = [true],), :fixed, 2)
        for bad in ([NaN], [Inf], [-Inf], [1.5], [1e100], [0], [4],
                    [typemax(UInt)], [big(typemax(Int)) + 1])
            @test_throws ArgumentError mask(bad)
        end
        for key in (false, "", "1.5", "bad", "9999999999999999999999999",
                    :bad, nothing, missing, 1.5, 0, 4, typemax(UInt))
            @test_throws ArgumentError mask(Dict{Any,Any}(key => 0))
        end
        for value in (missing, nothing, "0", NaN, Inf, -Inf, 1)
            @test_throws ArgumentError mask(Dict{Any,Any}(1 => value))
        end
        # `true` counts as index 1, as it did before these guards: a working call stays working.
        @test mask(Dict(true => 0)) == Bool[1, 0, 0]
        @test mask(Integer[true, 2]) == Bool[1, 1, 0]
        @test_throws ArgumentError mask(Bool[true])
        @test_throws ArgumentError mask([0.0, 1.0])
    end

    @testset "Free coordinates, initialization and generic expansion" begin
        fixed = Bool[1, 0, 1, 0]
        @test G._fixed_init_free(nothing, fixed, "init") === nothing
        @test G._fixed_init_free([NaN, 2.0, Inf, 4.0], fixed, "init") == [2.0, 4.0]
        @test G._fixed_init_free([1, 2, 3, 4], fixed, "init") isa Vector{Float64}
        @test isempty(G._fixed_init_free([NaN, Inf], trues(2), "init"))
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError G._fixed_init_free([0.0, bad, 0.0, 1.0], fixed, "init")
        end
        @test_throws ArgumentError G._fixed_init_free([big"1e400"], falses(1), "init")
        @test_throws ArgumentError G._fixed_init_free([1.0], fixed, "init")
        rng = Random.Xoshiro(1801)
        X = randn(rng, 2, 3, 4)
        sliced, free = G._slice_fixed_X(X, fixed)
        @test free == [2, 4]
        @test sliced == X[:, :, free]
        @test size(first(G._slice_fixed_X(X, trues(4)))) == (2, 3, 0)
        @test_throws ArgumentError G._slice_fixed_X(X, trues(3))
        @test G._expand_fixed_zero(Float32[2, 4], fixed) === nothing ||
            G._expand_fixed_zero(Float32[2, 4], fixed) == Float32[0, 2, 0, 4]
        @test eltype(G._expand_fixed_zero(Float32[2, 4], fixed)) === Float32
        @test G._expand_fixed_zero(Float64[], trues(2)) == zeros(2)
        @test_throws ArgumentError G._expand_fixed_zero([1.0], fixed)
        expand = x -> G._expand_fixed_zero(x, fixed)
        @test ForwardDiff.jacobian(expand, [2.0, 4.0]) ==
            [0.0 0.0; 1.0 0.0; 0.0 0.0; 0.0 1.0]
    end

    @testset "Observed-cell standardisation" begin
        standardise = G._standardise_cov_design
        X = reshape([1.0, 10.0, 3.0, 14.0], 2, 2, 1)
        original = copy(X)
        Xs, centre, scale = standardise(X)
        @test X == original
        @test centre == reshape([2.0, 12.0], 2, 1)
        @test scale == [2.0]
        @test Xs[:, :, 1] == [-0.5 0.5; -1.0 1.0]
        @test Xs[:, :, 1] .* scale[1] .+ centre[:, 1] ≈ X[:, :, 1]
        @test standardise(X, trues(2, 2)) == (Xs, centre, scale)
        for obs in (trues(2, 1), trues(3, 2), trues(4), trues(2, 2, 1),
                    ones(Int, 2, 2), fill(missing, 2, 2))
            @test_throws ArgumentError standardise(X, obs)
        end
        for bad in (NaN, Inf, -Inf)
            contaminated = copy(X)
            contaminated[1, 1, 1] = bad
            @test_throws ArgumentError standardise(contaminated)
            obs = trues(2, 2)
            obs[1, 1] = false
            masked, m, s = standardise(contaminated, obs)
            @test m[:, 1] == [3.0, 12.0]
            @test s == [2.0]
            @test all(isfinite, masked[:, :, 1][obs])
            @test !isfinite(masked[1, 1, 1])
        end
        ignored = fill(NaN, 2, 2, 1)
        ignored_X, ignored_m, ignored_s = standardise(ignored, falses(2, 2))
        @test all(isnan, ignored_X)
        @test ignored_m == zeros(2, 1)
        @test ignored_s == ones(1)
        constant = fill(0.1, 2, 17, 1)
        @test standardise(constant) == (constant, zeros(2, 1), ones(1))
        for dims in ((0, 2, 1), (2, 0, 1), (2, 2, 0), (0, 0, 0))
            p, n, q = dims
            A, m, s = standardise(zeros(dims))
            @test size(A) == dims
            @test m == zeros(p, q)
            @test s == ones(q)
        end
        @test_throws ArgumentError standardise(fill(floatmax(Float64), 1, 2, 1))
        @test_throws ArgumentError standardise(fill(big"1e400", 1, 1, 1))
        @test_throws ArgumentError standardise(reshape([-big"1e-400", big"1e-400"], 1, 2, 1))

        @testset "Extreme finite population standard deviations" begin
            for a in (1e200, 1e-200)
                extreme = reshape([-a, a], 1, 2, 1)
                original_extreme = copy(extreme)
                Z, m, s = standardise(extreme)
                @test extreme == original_extreme
                @test m == zeros(1, 1)
                @test s == [a]
                @test all(isfinite, Z)
                @test vec(Z) == [-1.0, 1.0]
                @test Z .* s[1] == extreme

                # The population SD is not generally the largest deviation.
                three = reshape([-a, 0.0, a], 1, 3, 1)
                Z3, m3, s3 = standardise(three)
                @test m3 == zeros(1, 1)
                @test isfinite(s3[1]) && s3[1] > 0
                @test s3[1] / a ≈ sqrt(2 / 3)
                @test vec(Z3) ≈ [-sqrt(3 / 2), 0.0, sqrt(3 / 2)]

                # Only observed deviations contribute to the scaling factor.
                masked = reshape([-a, a, NaN], 1, 3, 1)
                Zm, mm, sm = standardise(masked, Bool[1 1 0])
                @test mm == zeros(1, 1)
                @test sm == [a]
                @test Zm[1, 1:2, 1] == [-1.0, 1.0]
                @test isnan(Zm[1, 3, 1])

                # A zero-variance trait must not distort the shared scale.
                mixed = reshape([-a, 0.0, a, 0.0], 2, 2, 1)
                Zmix, mmix, smix = standardise(mixed)
                @test mmix == zeros(2, 1)
                @test smix == [a]
                @test Zmix[:, :, 1] == [-1.0 1.0; 0.0 0.0]
                flat = fill(a, 1, 2, 1)
                @test standardise(flat) == (flat, zeros(1, 1), ones(1))
            end
        end

        @testset "Standardisation preserves ForwardDiff partials" begin
            design_scale = x -> last(standardise(reshape(x, 1, 2, 1)))[1]
            @test ForwardDiff.gradient(design_scale, [-2.0, 2.0]) ≈ [-0.5, 0.5]
            design_mean = x -> standardise(reshape(x, 1, 2, 1))[2][1, 1]
            @test ForwardDiff.gradient(design_mean, [-2.0, 2.0]) ≈ [0.5, 0.5]
            for a in (1e200, 1e-200)
                scaled_sd = x -> design_scale([-a * x, a * x]) / a
                @test ForwardDiff.derivative(scaled_sd, 1.0) ≈ 1.0
            end
        end
    end

    @testset "Optimizer method instances and immutable receipts" begin
        stages = G.OptimizerStage[]
        lb = Optim.LBFGS()
        bg = Optim.BFGS()
        @test G._optimizer_method(nothing, lb; route = "unit") === lb
        @test G._optimizer_method(:lbfgs, bg; route = "unit") isa Optim.LBFGS
        @test G._optimizer_method(:bfgs, lb; route = "unit") isa Optim.BFGS
        @test G._optimizer_method(bg, lb; route = "unit") === bg
        for bad in (:unknown, true, Optim.BFGS, missing)
            @test_throws ArgumentError G._optimizer_method(bad, lb; route = "unit")
        end
        @test G._last_accepted_optimizer(stages) === nothing
        @test_throws ArgumentError G._optimizer_record(nothing, stages)
        for bad in (nothing, missing, Optim.BFGS, typeof(lb))
            @test_throws ArgumentError G._optimizer_stage!(stages, :bad, bad, :analytic,
                (;), nothing)
            @test_throws ArgumentError G._optimizer_stage!(stages, :bad, bad, :analytic,
                (;), nothing; accepted = false)
            @test isempty(stages)
        end
        controls = (iterations = 3,)
        result = Ref(1.0)
        @test G._optimizer_stage!(stages, :first, lb, :analytic, controls, result;
            accepted = false) === result
        @test G._last_accepted_optimizer(stages) === nothing
        @test_throws ArgumentError G._optimizer_record(nothing, stages)
        @test G._optimizer_stage!(stages, :second, bg, :analytic, controls, result) === result
        G._optimizer_stage!(stages, :restart, lb, :analytic, controls, nothing; accepted = false)
        @test G._last_accepted_optimizer(stages) === bg
        record = G._optimizer_record(:bfgs, stages; controls = controls, derivative = :analytic)
        @test record.actual === Optim.BFGS
        @test record.requested === :bfgs
        @test record.derivative === :analytic
        @test record.controls == controls
        @test record.stages[2].result === result
        @test !record.stages[3].accepted
        @test G._optimizer_record(nothing, stages; actual = lb).actual === Optim.LBFGS
        for bad in (missing, Optim.BFGS, typeof(lb))
            @test_throws ArgumentError G._optimizer_record(nothing, stages; actual = bad)
            malformed = [G.OptimizerStage(:bad, bad, :analytic, (;), nothing, true)]
            @test_throws ArgumentError G._optimizer_record(nothing, malformed)
        end
        empty!(stages)
        @test length(record.stages) == 3
        @test G.optimizer_info((legacy = true,)) === nothing
        @test G.optimizer_info((optimizer_info = record,)) === record
        @test_throws ArgumentError G._check_optimizer_refit((optimizer_info = record,), "profile")
        @test G._check_optimizer_refit((legacy = true,), "profile") === nothing
        @test G._refuse_optimizer(nothing, "unit", "test") === nothing
        @test_throws ArgumentError G._refuse_optimizer(:bfgs, "unit", "test")
    end

    @testset "Destination-B inference boundary" begin
        info = G._destination_b_fixed_effect_information
        never = x -> error("invalid inputs must not reach the objective")
        for q in (true, false, 0, -1, 3, typemax(UInt))
            @test_throws ArgumentError info(never, zeros(2), q; converged = true)
        end
        @test_throws ArgumentError info(never, Float64[], 1; converged = true)
        for tol in (NaN, Inf, -Inf, 0.0, -1.0, true, false)
            @test_throws ArgumentError info(never, zeros(2), 1;
                converged = true, gradient_tolerance = tol)
        end
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError info(never, [0.0, bad], 1; converged = true)
            @test_throws ArgumentError info(never, [bad, 0.0], 1; converged = true)
        end
        @test_throws ArgumentError info(never, Any[0.0, missing], 1; converged = true)
        stopped = info(never, zeros(2), 1; converged = false)
        @test stopped.status === :not_converged
        @test stopped.covariance === nothing
        redundant = info(never, zeros(2), 1; converged = true, structural_redundancy = true)
        @test redundant.status === :nonidentifiable
        @test redundant.covariance === nothing
        objective = x -> 2 * x[1]^2 + x[1] * x[2] + x[2]^2
        result = info(objective, zeros(2), 1; converged = true, gradient_tolerance = 1f-4)
        @test result.status === :available
        @test result.covariance isa Matrix
        @test size(result.covariance) == (1, 1)
        @test result.covariance[1, 1] ≈ 2 / 7 atol = 1e-6
        @test isfinite(result.gradient_norm)
        @test result.gradient_norm <= 1e-4
    end

    @testset "Covariance block integrity and label dimensions" begin
        block = G._destination_b_fixed_covariance_block
        C = [2.0 0.25; 0.25 1.0]
        @test block(C, 1, 2) == reshape([2.0], 1, 1)
        @test block(C, 2, 2) == C
        @test block(C, 2, 2) !== C
        @test block(Symmetric(C), 2, 2) isa Matrix{Float64}
        @test_throws ArgumentError block(ones(2, 3), 1, 2)
        @test_throws ArgumentError block(ones(1, 1), 1, 2)
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError block([1.0 bad; bad 1.0], 2, 2)
            @test_throws ArgumentError block(reshape([bad], 1, 1), 1, 1)
        end
        for bad in (0.0, -0.0, -1.0)
            @test_throws ArgumentError block(reshape([bad], 1, 1), 1, 1)
        end
        grouped = grouped_fixture()
        @test G._destination_b_fixed_labels(grouped) == ["trait1"]
        @test_throws ArgumentError summary(grouped, grouped.response .+ 1.0)
        @test_throws ArgumentError summary(grouped, zeros(2, 2))
        empty!(grouped.parameter_labels)
        @test_throws ArgumentError G._destination_b_fixed_labels(grouped)
        @test_throws ArgumentError summary(grouped, grouped.response)
        precision = precision_fixture()
        @test G._destination_b_fixed_labels(precision) == ["trait1", "trait2"]
        push!(precision.coefficient_names, "extra")
        @test_throws ArgumentError G._destination_b_fixed_labels(precision)
        pop!(precision.coefficient_names)
        pop!(precision.coefficient_names)
        @test_throws ArgumentError G._destination_b_fixed_labels(precision)
    end
end

end # module TestW18AFixedCoeffOptimizerDestBGuards
