module ResponseCoefficientPrecisionOracle

using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test

out = only(ARGS)
read_table(name, type = Float64) = readdlm(joinpath(out, name * ".csv"), ',', type; header = true)
raw, _ = read_table("training", Any)
long = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), x = Float64.(raw[:, 3]),
         value = Float64.(raw[:, 5]), y_slope = Float64.(raw[:, 6]))
K, heading = read_table("kernel")
labels = String.(vec(heading))
A, _ = read_table("relationship-animal-matrix")
Q_dense = inv(Symmetric(A))
Q, header = read_table("precision-animal-augmented")
augmented = String.(vec(header))
permutation = reverse(eachindex(augmented))
Q_sparse = sparse(Q[permutation, permutation])
Q_phylo = sparse(inv(Symmetric(K)))
pd, _ = read_table("precision-pedigree", Any)
parents(values) = [value == "NA" ? missing : String(value) for value in values]
pedigree = (; id = reverse(String.(pd[:, 1])), sire = reverse(parents(pd[:, 2])),
            dam = reverse(parents(pd[:, 3])))
tree = read(joinpath(out, "precision-tree.nwk"), String)

@testset "Pinned pedigree covariance and sparse precision builders" begin
    ordered = (; id = reverse(pedigree.id), sire = reverse(pedigree.sire), dam = reverse(pedigree.dam))
    covariance, covariance_header = read_table("precision-pedigree-covariance")
    precision, precision_header = read_table("precision-pedigree-inverse")
    @test ordered.id == String.(vec(covariance_header)) == String.(vec(precision_header))
    actual_covariance = pedigree_to_A(ordered)
    actual_precision = pedigree_to_Ainv_sparse(ordered)
    @test actual_covariance isa Matrix
    @test issparse(actual_precision)
    @test actual_covariance ≈ covariance atol=1e-13 rtol=0
    @test actual_precision ≈ precision atol=1e-13 rtol=0
    @test actual_precision * actual_covariance ≈ I atol=1e-13 rtol=0
end

function check(fit, key)
    summary, _ = read_table("precision-$key-summary", Any)
    ll, rho, sigma, kind, rho_status, part, observations = vec(summary)
    source, _ = read_table("precision-$key-source")
    coefficient, _ = read_table("precision-$key-coefficient")
    report = extract_Sigma(fit; level = "column_coef")
    @test report.source == (; type = kind, grouping = "response", labels)
    @test report.rho_status == rho_status
    @test string(report.part) == part
    @test report.rho ≈ rho atol=3e-5 rtol=0
    @test report.K_rho ≈ source atol=3e-5 rtol=0
    @test report.Sigma ≈ coefficient atol=3e-5 rtol=0
    @test kron(report.K_rho, report.Sigma) ≈ kron(source, coefficient) atol=4e-5 rtol=0
    @test loglikelihood(fit) ≈ ll atol=1e-7 rtol=0
    @test fit.sigma_eps ≈ sigma atol=3e-6 rtol=0
    @test nobs(fit) == observations
    expected, _ = read_table("precision-$key-prediction", Any)
    predictions = Dict((Int(row[1]), String(row[2])) => Float64(row[3]) for row in eachrow(expected))
    fitted_rows = predict(fit)
    @test length(fitted_rows.est) == length(predictions)
    @test all(isapprox(v, predictions[(u, r)]; atol = 3e-6, rtol = 0)
        for (u, r, v) in zip(fitted_rows.unit, fitted_rows.response, fitted_rows.est))
    return report
end

@testset "Pinned Gaussian coefficient fits from precision and tree inputs" begin
    cases = (
        ("animal_dense_inverse", :(value ~ 1 + x + animal_coef(1 + x | response, Ainv = Q_dense, rho = 0.58)),
         (; Q_dense), labels),
        ("animal_sparse_inverse", :(value ~ 1 + x + animal_coef(1 + x | response, Ainv = Q_sparse, rho = 0.58)),
         (; Q_sparse), augmented[permutation]),
        ("animal_dense_endpoint", :(y_slope ~ 1 + x + animal_coef(0 + x | response, Ainv = Q_dense)),
         (; Q_dense), labels),
        ("animal_sparse_endpoint", :(y_slope ~ 1 + x + animal_coef(0 + x | response, Ainv = Q_sparse)),
         (; Q_sparse), augmented[permutation]),
        ("animal_pedigree", :(value ~ 1 + x + animal_coef(1 + x | response, pedigree = pedigree, rho = 0.58)),
         (; pedigree), nothing),
        ("animal_pedigree_endpoint", :(y_slope ~ 1 + x + animal_coef(0 + x | response, pedigree = pedigree)),
         (; pedigree), nothing),
        ("phylo_sparse_inverse", :(value ~ 1 + x + phylo_coef(1 + x | response, vcv = Q_phylo, rho = 0.58)),
         (; Q_phylo), labels),
        ("phylo_sparse_estimated", :(value ~ 1 + x + phylo_coef(1 + x | response, vcv = Q_phylo)),
         (; Q_phylo), labels),
        ("phylo_sparse_endpoint", :(y_slope ~ 1 + x + phylo_coef(0 + x | response, vcv = Q_phylo, rho = 1)),
         (; Q_phylo), labels),
        ("phylo_tree", :(value ~ 1 + x + phylo_coef(1 + x | response, tree = tree, rho = 0.58)),
         (; tree), nothing),
        ("phylo_tree_endpoint", :(y_slope ~ 1 + x + phylo_coef(0 + x | response, tree = tree, rho = 1)),
         (; tree), nothing)
    )
    reports = Dict{String,NamedTuple}()
    for (key, formula, kernel_env, kernel_labels) in cases
        @testset "$key" begin
            fit = gllvm(formula, long; response = "response", unit = "unit", kernel_env, kernel_labels)
            reports[key] = check(fit, key)
        end
    end
    @test reports["animal_dense_endpoint"].K_rho ≈ A + 1e-8I atol=1e-12 rtol=0
    @test reports["animal_sparse_endpoint"].K_rho ≈ A atol=1e-12 rtol=0
    @test reports["phylo_sparse_endpoint"].K_rho ≈ K atol=1e-12 rtol=0
    @test all(isapprox.(diag(reports["phylo_tree_endpoint"].K_rho), 1.0; atol = 1e-12, rtol = 0))

    @test_throws ArgumentError gllvm(cases[2][2], long;
        kernel_env = (; Q_sparse), kernel_labels = ["invalid"; augmented[permutation][1:end-1]])
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + animal_coef(1 + x | response, A = A, Ainv = Q_dense)),
        long; kernel_env = (; A, Q_dense))
    @test_throws ArgumentError gllvm(cases[11][2], long; kernel_env = (; tree), kernel_labels = labels)
    Q_bad = -Q_dense
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + animal_coef(1 + x | response, Ainv = Q_bad)),
        long; kernel_env = (; Q_bad), kernel_labels = labels)
end

end
