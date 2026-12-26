module TestW18APriorTablePsiAdmissionGuards

using Test, GLLVModels, LinearAlgebra, SparseArrays, Random

const GM = GLLVModels
const FD = GLLVModels.ForwardDiff

# Tiny named source records exercise the resolver independently of source
# constructors, optimization, or likelihood assembly.
function source_record(; name=:oak, projection=Matrix{Float64}(I, 2, 2),
        covariance=[1.0 0.2; 0.2 1.0])
    return (; name, projection, covariance, mode=:latent, rank=1,
        unique=true, common=false)
end

function precision_record(; labels=["root", "tip"], scale=2.0,
        log_det=log(5.0))
    Q = sparse([3.0 -1.0; -1.0 2.0])
    return GM.PrecisionPhy{Float64}(1, 2, Q, log_det, scale, [2], labels)
end

function gate_error(phy, tag)
    caught = try
        GM._validate_precision_fit_input(phy)
        nothing
    catch err
        err
    end
    @test caught isa ArgumentError
    @test caught isa ArgumentError && occursin("GJL-GATE-PRECISION-FIT-" * tag, caught.msg)
end

@testset "W18A prior-table and Psi admission" begin
    fixed = (prior="normal(0,2)", class=:fixef, coef="all")
    ridge = (prior="ridge(4)", class=:loading, coef="all")
    residual = (prior="gamma(1,2)", class=:residual_sd,
        coef="(Intercept)", scale="natural_sd")
    psi = (prior="gamma(0.5,2)", class=:unique_variance,
        coef="", trait=:b, kernel=:oak)
    sources = [source_record()]
    traits = [:a, :b]
    direct = (kernel=:oak, trait=:b, shape=2.0, rate=4.0)

    @testset "response dimensions and names" begin
        for resolve in (GM._resolve_binomial_prior_table,
                        GM._resolve_gaussian_intercept_prior_table)
            for p in (0, -1, true, false, big(typemax(Int)) + 1)
                @test_throws ArgumentError resolve([fixed], p)
            end
            for names in ("ab", :a, 1, [:a], [:a, :a], Any[:a, "a"],
                    Any[:a, 2], Any[:a, missing], Any[:a, true],
                    ["a", " \t"], reshape([:a, :b], 1, 2))
                @test_throws ArgumentError resolve([fixed], 2; response_names=names)
            end
            result = resolve([fixed], 2; response_names=(:a, "b"))
            @test result.response_names isa Vector{String}
            @test result.response_names == ["a", "b"]
            @test [r.index for r in result.rows] == [1, 2]
            @test GM._gllvm_prior_target_names(result) == ["a::(Intercept)", "b::(Intercept)"]
            @test result.rows[1].args !== result.rows[2].args
            @test resolve(NamedTuple[], 2).response_names == ["trait_1", "trait_2"]
            @test isempty(resolve(NamedTuple[], 1).rows)
            named = merge(fixed, (coef="a::(Intercept)",))
            @test_throws ArgumentError resolve([fixed, named], 2; response_names=traits)
        end
    end

    @testset "legacy ridge and derived Gamma parameters" begin
        for bad in (NaN, -Inf, -1.0, -0.0, 0, false, true)
            @test_throws ArgumentError GM._resolve_binomial_prior_table(
                [fixed], 2; legacy_loading_ridge=bad)
        end
        bin = GM._resolve_binomial_prior_table([ridge], 2; legacy_loading_ridge=Inf)
        @test bin.table_loading_lambda == 4.0
        @test GM._gllv_prior_table_controls([ridge]).loading_ridge == 0.5
        @test isinf(GM._gllv_prior_table_controls([merge(ridge, (prior="ridge(0)",))]).loading_ridge)
        @test GM._resolve_binomial_prior_table([fixed], 2;
            legacy_loading_ridge=0.5).table_loading_lambda === nothing
        @test_throws ArgumentError GM._resolve_binomial_prior_table(
            [ridge], 2; legacy_loading_ridge=0.5)

        # Both arguments parse as finite, valid Float64 numbers. Their
        # quotient is not representable in the route's parameterization.
        bad_residual = merge(residual, (prior="gamma(1e-200,1e200)",))
        @test_throws ArgumentError GM._resolve_gaussian_intercept_prior_table(
            [bad_residual], 2)
        bad_psi = merge(psi, (prior="gamma(1e-200,1e200)",))
        @test_throws ArgumentError GM._resolve_gaussian_source_prior_table(
            [bad_psi], sources, [:x], traits, 2)
        gauss = GM._resolve_gaussian_intercept_prior_table([residual], 2)
        @test only(gauss.rows).args == [1.0, 2.0]
        @test only(gauss.rows).target == "sigma::(Intercept)"
        @test isfinite(GM._gllvm_gaussian_intercept_prior_nll(gauss, zeros(2), 0.5))
        @test GM._gllvm_gaussian_intercept_prior_objective(
            [0.0, 0.0, -1000.0], zeros(2, 2), gauss) == GM._NLL_SENTINEL
    end

    @testset "source table coefficient identities" begin
        for names in (nothing, :x, "x", [""], [" \t"], [1], [true],
                Any[:x, missing], Any[:x, "x"], reshape([:x], 1, 1))
            @test_throws ArgumentError GM._resolve_gaussian_source_prior_table(
                [fixed], sources, names, nothing, 2)
        end
        @test_throws ArgumentError GM._resolve_gaussian_source_prior_table(
            [fixed], sources, String[], nothing, 2)
        rows, names = GM._resolve_gaussian_source_prior_table(
            [fixed], sources, (:x, :y), nothing, 2)
        @test names === nothing
        @test [r.coefficient for r in rows] == [:x, :y]
        @test [r.parameter_index for r in rows] == [1, 2]
        empty_rows, empty_names = GM._resolve_gaussian_source_prior_table(
            NamedTuple[], sources, String[], nothing, 2)
        @test isempty(empty_rows) && isempty(empty_names)
        psi_only, _ = GM._resolve_gaussian_source_prior_table(
            [psi], sources, String[], traits, 2)
        @test only(psi_only).parameter_index == 4
        @test only(psi_only).rate == 4.0
    end

    @testset "Psi layout and kernel admission" begin
        resolve = GM._resolve_psi_sd_priors
        for p in (true, false, 0, -1, 2.0, big(typemax(Int)) + 1)
            @test_throws ArgumentError resolve([direct], sources, traits, p, 0)
        end
        for q in (true, false, -1, 1.5, typemax(Int), typemax(Int)-3,
                big(typemax(Int)) + 1)
            @test_throws ArgumentError resolve([direct], sources, traits, 2, q)
        end
        @test only(resolve([direct], sources, traits, 2,
            typemax(Int)-4)).parameter_index == typemax(Int)
        for badnames in (nothing, "ab", :a, ["a", " \t"], Any[:a, "a"],
                reshape(traits, 2, 1))
            @test_throws ArgumentError resolve([direct], sources, badnames, 2, 0)
        end
        @test_throws ArgumentError resolve([direct], empty(sources), traits, 2, 0)
        for name in ("", "   ", Symbol("\t"), 7)
            @test_throws ArgumentError resolve([direct], [source_record(; name)], traits, 2, 0)
        end
        independent = [1.0 0.0; 0.0 2.0]
        # Independent patterns alone do not establish unambiguous names.
        duplicate = source_record(name="oak", covariance=independent)
        @test_throws ArgumentError resolve([direct], (first(sources), duplicate), traits, 2, 0)
        @test_throws ArgumentError resolve([direct],
            [first(sources), source_record(name=:pine)], traits, 2, 0)
        second = source_record(name=:pine, covariance=independent)
        both = [first(sources), second]
        @test_throws ArgumentError resolve([direct], both, traits, 2, typemax(Int)-7)
        other = merge(direct, (kernel=:pine, trait=:a))
        resolved = resolve([direct, other], both, (:a, :b), 2, 1)
        @test [r.parameter_index for r in resolved] == [5, 8]
        @test [r.kernel for r in resolved] == [:oak, :pine]
        @test all(r -> r.mean == 0.5 && r.measure === :natural_sd &&
            !r.jacobian && r.once_per_target, resolved)
        for bad in (source_record(projection=zeros(0, 2)),
                    source_record(projection=zeros(2, 0), covariance=zeros(0, 0)),
                    source_record(projection=zeros(2, 3)),
                    source_record(covariance=ones(2, 3)),
                    source_record(covariance=zeros(2, 2)),
                    source_record(projection=zeros(2, 2)),
                    source_record(covariance=[NaN 0.0; 0.0 1.0]),
                    source_record(projection=[Inf 0.0; 0.0 1.0]),
                    source_record(projection=fill(1e200, 2, 2)),
                    source_record(covariance=fill(floatmax(Float64), 2, 2)))
            @test_throws ArgumentError resolve([direct], [bad], traits, 2, 0)
        end
        mismatch = source_record(name=:pine, projection=ones(3, 2))
        @test_throws ArgumentError resolve([direct], [first(sources), mismatch], traits, 2, 0)
        @test_throws ArgumentError resolve([merge(direct, (rate=nextfloat(0.0),))],
            sources, traits, 2, 0)
        @test_throws ArgumentError resolve([direct, direct], sources, traits, 2, 0)
        @test only(resolve([direct], sources, traits, 2, 0)).parameter_index == 4
    end

    @testset "mixed targets retain generic optimizer coordinates" begin
        rows, names = GM._resolve_gaussian_source_prior_table(
            [fixed, psi], sources, [:x], traits, 2)
        @test names == ["a", "b"]
        @test [r.target for r in rows] == [:fixef, :unique_variance]
        @test [r.parameter_index for r in rows] == [1, 5]
        rng = Random.Xoshiro(1801)
        theta = randn(rng, 5)
        theta[5] = log(0.3)
        penalty = t -> GM._source_prior_table_penalty(t, rows)
        psi_penalty = t -> GM._psi_sd_penalty(t, rows[2:2])
        @test isfinite(penalty(theta))
        @test psi_penalty(theta) ≈ 4.0 * 0.3 - log(0.3) - 2log(4.0)
        @test FD.gradient(penalty, theta) ≈ [theta[1]/4, 0.0, 0.0, 0.0, 0.2]
        @test FD.gradient(psi_penalty, theta) ≈ [0.0, 0.0, 0.0, 0.0, 0.2]
        @test FD.hessian(psi_penalty, theta)[5, 5] ≈ 1.2
        @test GM._psi_sd_penalty(Float32[1, 2], NamedTuple[]) === 0.0f0
        bin = GM._resolve_binomial_prior_table([fixed], 2)
        @test FD.gradient(t -> GM._gllvm_prior_nll(bin, t, zeros(2, 0)),
            [1.0, -2.0]) ≈ [0.25, -0.5]
    end

    @testset "precision CSC and metadata admission" begin
        raw = precision_record()
        admitted = GM._validate_precision_fit_input(raw)
        @test admitted isa GM.PrecisionPhy{Float64}
        @test admitted.Q == raw.Q
        @test admitted.scale == 2.0
        @test admitted.log_det == log(5.0)
        @test admitted.Q !== raw.Q
        @test admitted.node_labels !== raw.node_labels
        @test admitted.species_aug_id !== raw.species_aug_id
        nonzeros(raw.Q)[1] = 99.0
        raw.node_labels[1] = "changed"
        raw.species_aug_id[1] = 1
        @test admitted.Q[1, 1] == 3.0
        @test admitted.node_labels == ["root", "tip"]
        @test admitted.species_aug_id == [2]

        for label in ("", "    ", "\t\n")
            gate_error(precision_record(labels=[label, "tip"]), "LABEL")
        end
        preserved = precision_record(labels=[" root ", "tip"])
        @test GM._validate_precision_fit_input(preserved).node_labels == [" root ", "tip"]
        for x in (NaN, Inf, -Inf)
            gate_error(precision_record(log_det=x), "NONFINITE")
            gate_error(precision_record(scale=x), "SCALE")
        end
        gate_error(precision_record(log_det=log(5.0)+1e-5), "LOGDET")
        close = precision_record(log_det=log(5.0)+1e-10)
        @test GM._validate_precision_fit_input(close).log_det == close.log_det

        # Corrupt only after raw construction. No malformed sparse payload
        # should reach sparse arithmetic or the native Cholesky implementation.
        for (index, value) in ((1, 0), (1, 2), (2, 0), (2, 6), (3, 4), (3, 6))
            phy = precision_record()
            phy.Q.colptr[index] = value
            gate_error(phy, "DIM")
        end
        for (index, value) in ((1, 0), (2, 3), (2, 1), (3, 2))
            phy = precision_record()
            rowvals(phy.Q)[index] = value
            gate_error(phy, "DIM")
        end
        phy = precision_record()
        rowvals(phy.Q)[1:2] .= [2, 1]
        gate_error(phy, "DIM")
        phy = precision_record()
        pop!(phy.Q.colptr)
        gate_error(phy, "DIM")
        phy = precision_record()
        pop!(rowvals(phy.Q))
        gate_error(phy, "DIM")
        phy = precision_record()
        pop!(nonzeros(phy.Q))
        gate_error(phy, "DIM")
        phy = precision_record()
        nonzeros(phy.Q)[1] = NaN
        gate_error(phy, "NONFINITE")

        # Empty columns are legal CSC storage, even though this matrix is
        # singular and cannot be admitted as a precision.
        singular = GM.PrecisionPhy{Float64}(1, 2, sparse([1.0 0.0; 0.0 0.0]),
            0.0, 1.0, [2], ["root", "tip"])
        @test GM._precision_fit_validate_csc(singular.Q) === nothing
        gate_error(singular, "PD")
    end
end

end # module TestW18APriorTablePsiAdmissionGuards
