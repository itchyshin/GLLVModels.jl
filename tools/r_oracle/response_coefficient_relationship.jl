module ResponseCoefficientRelationshipOracle

using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
read_table(file, type = Any) = readdlm(joinpath(out, file * ".csv"), ',', type; header = true)
raw, _ = read_table("training")
long = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), x = Float64.(raw[:, 3]),
         value = Float64.(raw[:, 5]), y_slope = Float64.(raw[:, 6]))
K, heading = read_table("kernel", Float64)
labels = String.(vec(heading))
A, _ = read_table("relationship-animal-matrix", Float64)
Afull = [A zeros(size(A, 1)); zeros(1, size(A, 2)) 2.0]
n = length(labels)
reversed = n:-1:1
Krev = K[reversed, reversed]

function check(fit, key)
    reference, _ = read_table("relationship-$key-summary")
    loglik, rho, sigma, kind, rho_status, part, observations = vec(reference)
    report = extract_Sigma(fit; level = "column_coef")
    source, _ = read_table("relationship-$key-source", Float64)
    coefficient, _ = read_table("relationship-$key-coefficient", Float64)
    @test report.source.type == kind
    @test report.source.grouping == "response"
    @test report.source.labels == labels
    @test propertynames(report.source) == (:type, :grouping, :labels)
    @test report.rho_status == rho_status
    @test string(report.part) == part
    @test report.rho ≈ rho atol=3e-5 rtol=0
    @test report.K_rho ≈ source atol=3e-5 rtol=0
    @test report.Sigma ≈ coefficient atol=3e-5 rtol=0
    @test kron(report.K_rho, report.Sigma) ≈ kron(source, coefficient) atol=4e-5 rtol=0
    @test loglikelihood(fit) ≈ loglik atol=1e-7 rtol=0
    @test fit.sigma_eps ≈ sigma atol=3e-6 rtol=0
    @test nobs(fit) == observations
    reference_rows, _ = read_table("relationship-$key-prediction")
    expected = Dict((Int(r[1]), String(r[2])) => Float64(r[3]) for r in eachrow(reference_rows))
    predicted = predict(fit)
    @test length(predicted.est) == length(expected)
    @test all(isapprox(p, expected[(u, r)]; atol = 3e-6, rtol = 0)
        for (u, r, p) in zip(predicted.unit, predicted.response, predicted.est))
    @test predicted.est == fitted(fit)
    return report
end

@testset "Pinned dense phylogenetic and animal response coefficients" begin
    cases = (
        ("phylo_fixed", :(value ~ 1 + x + phylo_coef(1 + x | response, vcv = Krev, rho = 0.58)),
         (; Krev), labels[reversed]),
        ("phylo_estimated", :(value ~ 1 + x + phylo_coef(1 + x | response, vcv = K)),
         (; K), labels),
        ("phylo_slope_endpoint", :(y_slope ~ 1 + x + phylo_coef(0 + x | response, vcv = K, rho = 1)),
         (; K), labels),
        ("animal_fixed", :(value ~ 1 + x + animal_coef(1 + x | response, A = A, rho = 0.58)),
         (; A), labels),
        ("animal_default", :(value ~ 1 + x + animal_coef(1 + x | response, A = A)),
         (; A), labels),
        ("animal_slope_endpoint", :(y_slope ~ 1 + x + animal_coef(0 + x | response, A = A, rho = 1)),
         (; A), labels),
        ("animal_independent", :(value ~ 1 + x + animal_coef(1 + x || response, A = Afull, rho = 0)),
         (; Afull), [labels; "unused"])
    )
    for (key, form, kernel_env, kernel_labels) in cases
        @testset "$key" begin
            fit = gllvm(form, long; response = "response", unit = "unit", kernel_env, kernel_labels)
            report = check(fit, key)
            if key == "phylo_slope_endpoint" || key == "animal_slope_endpoint"
                source = key == "phylo_slope_endpoint" ? K : A
                @test report.K_rho ≈ source + 1e-8I atol=1e-13 rtol=0
            elseif key == "animal_default"
                @test report.K_rho ≈ A atol=1e-13 rtol=0
            end
        end
    end

    rows, wide_heading = read_table("relationship-wide-table", Float64)
    wide = NamedTuple{Tuple(Symbol.(vec(wide_heading)))}(Tuple(eachcol(rows)))
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    metadata, _ = read_table("relationship-wide-metadata")
    column_data = (; response = String.(metadata[:, 1]), region = String.(metadata[:, 2]))
    formula = :($lhs ~ 0 + region + x & region + phylo_coef(1 + x | response, vcv = K, rho = 0.58))
    check(gllvm(formula, wide; unit = "unit", column_data,
                kernel_env = (; K), kernel_labels = labels), "phylo_wide")

    Kbad = diagm(diag(K))
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + phylo_coef(1 + x | response, vcv = Kbad)),
        long; kernel_env = (; Kbad), kernel_labels = labels)
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + animal_coef(1 + x | response, A = A, rho = nothing)),
        long; kernel_env = (; A), kernel_labels = labels)
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + phylo_coef(1 + x | response, vcv = K, tree = tr)),
        long; kernel_env = (; K), kernel_labels = labels)
    @test_throws ArgumentError gllvm(:(value ~ 1 + x + phylo_coef(1 + x | response, vcv = Afull)),
        long; kernel_env = (; Afull), kernel_labels = [labels; "unused"])
end

end
