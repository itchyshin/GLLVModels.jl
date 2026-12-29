# Included by spatial_simulation.jl when COVARIANCE_DIR is supplied.
using LinearAlgebra: I, Symmetric, cholesky, diag, Diagonal
using Logging: with_logger, NullLogger

function check_spatial_covariance(reference, fitted_model, directory, mode)
    table_dir = get(ENV, "GLLVM_SPATIAL_TABLE_ORACLE", "")
    isempty(table_dir) || check_spatial_tables(reference, table_dir, mode)
    function read_covariance(name)
        path = joinpath(directory, "$mode-$name.tsv")
        return readdlm(path, '\t', Any; header=true)
    end
    function check_matrix(result, name)
        values, header = read_covariance(name)
        labels = String.(values[:, 1])
        @test result.rownames == labels
        @test collect(result.colnames) == String.(vec(header)[2:end])
        @test maximum(abs, Matrix(result) .- Float64.(values[:, 2:end])) < 3e-11
        @test result[labels[end], labels[1]] == result[end, 1]
    end
    quiet_sigma(; kwargs...) = with_logger(NullLogger()) do
        extract_Sigma(reference; kwargs...)
    end

    @testset "Spatial covariance $mode" begin
        @test extract_Sigma(reference) === nothing
        @test extract_Sigma(reference; level=:unit_obs) === nothing
        @test_throws ArgumentError extract_Omega(reference)
        @test_throws ArgumentError sigma(reference)
        residual = extract_residual_split(reference)
        expected, header = read_covariance("residual-split")
        @test keys(residual) == Tuple(Symbol.(vec(header)))
        @test residual.trait == expected[:, 1]
        @test hcat(residual.sigma2_d, residual.sigma2_e, residual.sigma2_total) ==
              Float64.(expected[:, 2:end])
        if mode in ("scalar", "indep")
            for part in (:total, :shared, :unique)
                @test_throws ArgumentError extract_Sigma(reference; level=:spatial, part)
            end
            @test_throws ArgumentError extract_Omega(reference; tiers=:spatial)
        else
            total = @test_logs (:info, r"spatial tier") extract_Sigma(reference; level=:spatial)
            @test keys(total) == (:Sigma, :R, :level, :part, :note)
            @test total.level == "spatial" && total.part == "total"
            @test only(total.note) isa String
            check_matrix(total.Sigma, "total")
            check_matrix(total.R, "correlation")
            shared = quiet_sigma(; level="spatial", part="shared")
            @test keys(shared) == (:Sigma, :level, :part, :note)
            @test shared.part == "shared"
            check_matrix(shared.Sigma, "shared")
            unique = quiet_sigma(; level=:spatial, part=:unique, link_residual=:none)
            @test keys(unique) == (:s, :level, :part, :note)
            @test unique.part == "unique"
            diagonal, _ = read_covariance("unique")
            @test unique.s.names == diagonal[:, 1]
            @test collect(unique.s) ≈ Float64.(diagonal[:, 2]) atol=3e-11 rtol=0
            @test unique.s[unique.s.names[end]] == unique.s[end]
            @test quiet_sigma(; level=:spatial, part=:psi).s == unique.s
            @test Matrix(total.Sigma) ≈ Matrix(shared.Sigma) + Diagonal(collect(unique.s))
            @test Matrix(quiet_sigma(; level=:spatial, link_residual=:none).Sigma) == Matrix(total.Sigma)

            # The response report uses no mesh covariance and no observation
            # variance. Project it independently to the fitted observation rows.
            keys_table, _ = read_covariance("projection-keys")
            rows = Int.(Base.unique(keys_table[:, 1]))
            p = length(reference.response_labels)
            grid = reference.row_order[rows]
            responses, locations = mod1.(grid, p), cld.(grid, p)
            model = reference.fit
            A = spde_projector(model.nodes, model.tris, reference.locations[locations, :])
            Cdiag, G = spde_fem(model.nodes, model.tris)
            Q = spde_precision(Cdiag, G, model.κ, 1.0)
            K = A * (cholesky(Symmetric(Q)) \ Matrix(A'))
            observation_variance = GLLVModels._spatial_observation_sd(model)^2
            projected = K .* Matrix(total.Sigma)[responses, responses] +
                        Diagonal(fill(observation_variance, length(rows)))
            projection, _ = read_covariance("projection")
            @test maximum(abs, projected .- Float64.(projection)) < 3e-11
            @test maximum(abs, diag(projected) .- diag(Matrix(total.Sigma))[responses]) > 0.01

            omega = extract_Omega(reference; tiers=:spatial)
            @test keys(omega) == (:Omega, :R_Omega, :tiers_used, :note, :residual_split)
            @test omega.tiers_used == ["spatial"]
            @test omega.residual_split == residual
            @test Matrix(omega.Omega) == Matrix(total.Sigma)
            @test Matrix(omega.R_Omega) == Matrix(total.R)
            repeated = extract_Omega(reference; tiers=("unit", :spatial, "spatial", :unit_obs),
                                     link_residual="none")
            @test keys(repeated) == (:Omega, :R_Omega, :tiers_used, :note)
            @test repeated.tiers_used == ["spatial", "spatial"]
            check_matrix(repeated.Omega, "omega-repeated")
            empty_report = extract_Omega(reference; tiers=[:unit, :unit_obs], link_residual=:none)
            @test isempty(empty_report.tiers_used)
            @test all(iszero, empty_report.Omega)
            @test all(ismissing, empty_report.R_Omega)
            @test_throws ArgumentError extract_Omega(reference; tiers=Symbol[])
            @test_throws ArgumentError extract_Omega(reference; tiers=:unfitted)
            @test_throws ArgumentError extract_Sigma(reference; level=:spatial, part=:unfitted)
            @test_throws ArgumentError extract_Sigma(reference; level=:spatial, link_residual=:unfitted)
            @test_throws ArgumentError extract_Omega(reference; tiers=:spatial, link_residual=:unfitted)
            @test Matrix(extract_Omega(reference; tiers=:spde).Omega) == Matrix(total.Sigma)
            if mode == "unique"
                alias = @test_logs (:warn, r"level spde is deprecated") (:info, r"spatial tier") (
                    extract_Sigma(reference; level=:spde))
                @test alias.level == "spatial" && Matrix(alias.Sigma) == Matrix(total.Sigma)
            end

            # Public extractors also operate on the independently optimized fit.
            fitted = with_logger(NullLogger()) do
                extract_Sigma(fitted_model; level=:spatial)
            end
            @test fitted.Sigma.rownames == fitted_model.response_labels
            @test all(isfinite, fitted.Sigma)
            @test Matrix(extract_Omega(fitted_model; tiers=:spatial).Omega) == Matrix(fitted.Sigma)
        end
    end
end

function check_spatial_tables(reference, directory, mode)
    sigma_table(; kwargs...) = extract_Sigma_table(reference; level=:spatial, kwargs...)

    function check_table(rows, name)
        values, header = readdlm(joinpath(directory, "$mode-$name.tsv"), '\t', Any; header=true)
        columns = Tuple(Symbol.(vec(header)))
        @test length(rows) == size(values, 1)
        @test all(row -> keys(row) == columns, rows)
        for (j, key) in enumerate(columns)
            @test all(zip(rows, values[:, j])) do (row, expected)
                observed = getproperty(row, key)
                ismissing(observed) ? expected == "NA" :
                observed isa Bool ? uppercase(string(observed)) == string(expected) :
                observed isa Real ? expected isa Real && isapprox(observed, expected; atol=3e-11, rtol=0) :
                observed == expected
            end
        end
    end

    @testset "Spatial covariance and correlation tables $mode" begin
        if mode in ("scalar", "indep")
            @test_throws ArgumentError sigma_table()
            @test_throws ArgumentError extract_correlations(reference)
            return
        end
        @test_throws ArgumentError extract_Sigma_table(reference)
        @test_throws ArgumentError sigma_table(; part=:unique, measure=:correlation)
        for entries in (:unique, :all, :upper, :lower, :offdiag, :diag)
            check_table(sigma_table(; entries), "covariance-$entries")
        end
        @test isequal(extract_Sigma_table(reference; level=:all), sigma_table())
        @test isequal(extract_Sigma_table(reference; level=(:unit, :spatial, "spatial")), sigma_table())
        check_table(sigma_table(; part=:shared, link_residual=:none), "shared")
        check_table(sigma_table(; part=:unique, entries=:upper), "unique")
        check_table(sigma_table(; measure=:correlation, entries=:offdiag), "correlation-table")

        total = with_logger(NullLogger()) do
            extract_Sigma(reference; level=:spatial).Sigma
        end
        labels = reverse(total.rownames)
        truth = reverse(Matrix(total) + 0.25I; dims=(1, 2))
        comparison = compare_Sigma_table(reference, truth; level=:spatial, truth_names=labels)
        check_table(comparison, "comparison")
        @test all(row -> row.comparison_status == "compared", comparison)

        check_table(extract_correlations(reference), "point")
        check_table(extract_correlations(reference; entries=:all), "point-all")
        check_table(extract_correlations(reference; entries=:offdiag), "point-offdiag")
        check_table(extract_correlations(reference; pair=("t4", "t1")), "pair")
        check_table(extract_correlations(reference; pair=(4, 1)), "pair-position")
        check_table(extract_correlations(reference; tier=:spatial, method="fisher-z", n_eff=80,
                                         level=.9, entries=:all), "fisher")
        check_table(extract_correlations(reference; method=:wald), "wald")
        boot = @test_logs (:info, r"Using Fisher-z Wald") extract_correlations(
            reference; method=:bootstrap, nsim=20, seed=584)
        check_table(boot, "bootstrap")
        check_table(extract_correlations(reference; method=:bootstrap, nsim=20,
                                         seed=584, entries=:all), "bootstrap-all")
        @test_throws ArgumentError extract_correlations(reference; method=:profile)
        @test_throws ArgumentError extract_correlations(reference; n_eff=3)
        @test_throws ArgumentError extract_correlations(reference; tier=:unit)
        @test_throws ArgumentError extract_correlations(reference; pair=("t1","t2"), entries=:all)
        @test_throws ArgumentError extract_correlations(reference; pair=("t1","t1"))
        @test_throws ArgumentError extract_correlations(reference; pair=(false,1))

        # Isolate the report's fitted-unit count without changing field
        # covariance. The paired R oracle reduces the same metadata.
        small = _SpatialGaussianFormulaFit(reference.fit, reference.y, reference.locations,
            reference.xy_cols, reference.unit_key, reference.response_key,
            reference.unit_labels[1:3], reference.response_labels, reference.coefficient_prefix,
            reference.row_order)
        unavailable = @test_logs (:warn, r"sample size") extract_correlations(small; method="fisher-z")
        check_table(unavailable, "small-count")
    end
end
