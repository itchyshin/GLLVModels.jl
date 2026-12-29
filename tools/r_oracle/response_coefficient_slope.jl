module ResponseCoefficientSlopeOracle

using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
read_table(name, type = Float64) = readdlm(joinpath(out, name * ".csv"), ',', type; header = true)
raw, _ = read_table("training", Any)
long = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), x = Float64.(raw[:, 3]),
         z = Float64.(raw[:, 4]), y_slope = Float64.(raw[:, 6]))
K, heading = read_table("kernel")
labels = String.(vec(heading))
A, _ = read_table("relationship-animal-matrix")
Ainv = inv(Symmetric(A))
tree = read(joinpath(out, "precision-tree.nwk"), String)
tree_raw, _ = read_table("slope-tree-training", Any)
tree_long = (; long..., y_slope = Float64.(tree_raw[:, 6]))
raw_spatial, _ = read_table("spatial-coef-long-rows", Any)
spatial_long = (; unit = String.(raw_spatial[:, 1]), response = String.(raw_spatial[:, 2]),
                 moisture = Float64.(raw_spatial[:, 4]), z = Float64.(raw_spatial[:, 5]),
                 value = Float64.(raw_spatial[:, 6]))
locations_raw, _ = read_table("spatial-coef-long-locations", Any)
locations = (; response = String.(locations_raw[:, 1]), east_km = Float64.(locations_raw[:, 3]),
             north_km = Float64.(locations_raw[:, 4]))
nodes, _ = read_table("spatial-coef-long-nodes")
triangles, _ = read_table("spatial-coef-long-triangles", Int)
mesh = make_mesh(locations, ("east_km", "north_km"); mesh = (nodes, triangles), id_col = "response")

function check(fit, key)
    summary, _ = read_table("slope-$key-summary", Any)
    ll, n, parameters, type, level, part = vec(summary)
    coefficients, heading = read_table("slope-$key-Sigma")
    correlation, _ = read_table("slope-$key-R")
    label_table, _ = read_table("slope-$key-labels", String)
    report = extract_Sigma(fit; level = "column_slope")
    @test propertynames(report) == (:Sigma, :R, :level, :part, :source, :predictors, :column_labels)
    @test report == extract_Sigma(fit; part = Symbol(part))
    @test_throws ArgumentError extract_Sigma(fit; level = :column_coef)
    @test String(report.level) == level
    @test String(report.part) == part
    @test report.source.type == type
    @test report.source.grouping == "response"
    @test report.predictors == String.(vec(heading))
    @test report.column_labels == report.source.labels == vec(label_table)
    @test report.Sigma ≈ coefficients atol=4e-5 rtol=0
    @test report.R ≈ correlation atol=4e-5 rtol=0
    @test loglikelihood(fit) ≈ ll atol=1e-7 rtol=0
    @test nobs(fit) == n
    @test dof(fit) == parameters
    expected_rows, _ = read_table("slope-$key-prediction", Any)
    expected = Dict((string(row[1]), String(row[2])) => Float64(row[3]) for row in eachrow(expected_rows))
    fitted_rows = predict(fit)
    @test length(fitted_rows.est) == length(expected)
    @test all(isapprox(v, expected[(string(u), r)]; atol = 6e-6, rtol = 0)
        for (u, r, v) in zip(fitted_rows.unit, fitted_rows.response, fitted_rows.est))
    if type == "spatial"
        range_data, _ = read_table("slope-$key-range")
        kappa, range = vec(range_data)
        geometry, geometry_heading = read_table("slope-$key-coordinates")
        source, _ = read_table("slope-$key-source")
        @test report.source.kappa ≈ kappa atol=3e-5 rtol=0
        @test report.source.practical_range ≈ range atol=3e-5 rtol=0
        @test report.source.K_column ≈ source atol=3e-5 rtol=0
        @test report.source.coordinates == geometry
        @test report.source.coordinate_columns == String.(vec(geometry_heading))
    end
    return report
end

@testset "Pinned Gaussian response-column slope workflows" begin
    cases = (
        ("iid_full", long, :(y_slope ~ 0 + response + slope(x + z | response)), (;)),
        ("iid_diagonal", long, :(y_slope ~ 0 + response + slope(x + z || response)), (;)),
        ("iid_single", long, :(y_slope ~ 0 + response + slope(x || response)), (;)),
        ("phylo_full", long, :(y_slope ~ 0 + response + phylo_slope(x + z | response, vcv = K)),
         (; kernel_env = (; K), kernel_labels = labels)),
        ("phylo_diagonal", long, :(y_slope ~ 0 + response + phylo_slope(x + z || response, vcv = K)),
         (; kernel_env = (; K), kernel_labels = labels)),
        ("phylo_tree", tree_long, :(y_slope ~ 0 + response + phylo_slope(x + z | response, tree = tree)),
         (; kernel_env = (; tree))),
        ("phylo_A", long, :(y_slope ~ 0 + response + phylo_slope(x + z | response, A = A)),
         (; kernel_env = (; A), kernel_labels = labels)),
        ("phylo_Ainv", long, :(y_slope ~ 0 + response + phylo_slope(x + z | response, Ainv = Ainv)),
         (; kernel_env = (; Ainv), kernel_labels = labels)),
        ("animal_full", long, :(y_slope ~ 0 + response + animal_slope(x + z | response, A = A)),
         (; kernel_env = (; A), kernel_labels = labels)),
        ("animal_diagonal", long, :(y_slope ~ 0 + response + animal_slope(x + z || response, Ainv = Ainv)),
         (; kernel_env = (; Ainv), kernel_labels = labels)),
        ("spatial_full", spatial_long, :(value ~ 0 + response + spatial_slope(moisture + z | response, mesh = mesh)),
         (; kernel_env = (; mesh))),
        ("spatial_diagonal", spatial_long, :(value ~ 0 + response + spatial_slope(moisture + z || response, mesh = mesh)),
         (; kernel_env = (; mesh)))
    )
    for (key, data, formula, options) in cases
        @testset "$key" begin
            fit = gllvm(formula, data; unit = "unit", response = "response", options...)
            report = check(fit, key)
            if key == "iid_single"
                @test report.part === :dep
            elseif endswith(key, "diagonal")
                @test iszero(report.Sigma[1, 2])
            end
        end
    end
    @test all(sym -> sym in names(GLLVModels), (:slope, :phylo_slope, :animal_slope, :spatial_slope))
    @test GLLVModels.slope(:(x | response)).basis == ["x"]
    @test !GLLVModels.phylo_slope(:(x | response); vcv = K).intercept
    @test GLLVModels.animal_slope(:(x | response); A).rho === 1.0
    @test GLLVModels.spatial_slope(:(moisture | response); mesh).helper === :spatial_slope
    @test_throws ArgumentError gllvm(:(y_slope ~ 1 + slope(1 + x | response)), long)
    @test_throws ArgumentError gllvm(:(y_slope ~ 1 + slope(x + x | response)), long)
    @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1 + slope(x | response)), (; unit = [1, 2], x = [1, 2], a = [1, 2], b = [2, 3]))
    @test_throws ArgumentError gllvm(:(value ~ 1 + spatial_slope(moisture | response, mesh)), spatial_long;
                                    kernel_env = (; mesh))
    @test_throws ArgumentError GLLVModels.phylo_slope(:(x | response); vcv = K, A)
end

end
