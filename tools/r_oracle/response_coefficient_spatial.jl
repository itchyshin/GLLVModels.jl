module ResponseCoefficientSpatialOracle

using DelimitedFiles, ForwardDiff, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
read_table(name, type = Float64) =
    readdlm(joinpath(out, "spatial-coef-$name.csv"), ',', type; header = true)
number(x) = x isa Real ? Float64(x) : missing

function long_table(key)
    rows, _ = read_table("$key-rows", Any)
    return (; unit = String.(rows[:, 1]), response = String.(rows[:, 2]), moisture = Float64.(rows[:, 4]),
             z = Float64.(rows[:, 5]), value = number.(rows[:, 6]))
end

function mesh_fixture(key; permuted = false, id_col = "response")
    loc, _ = read_table("$key-locations", Any)
    rows = permuted ? reverse(axes(loc, 1)) : axes(loc, 1)
    locations = (; response = String.(loc[rows, 1]), pathway = String.(loc[rows, 2]),
                 east_km = Float64.(loc[rows, 3]), north_km = Float64.(loc[rows, 4]))
    nodes, _ = read_table("$key-nodes")
    triangles, _ = read_table("$key-triangles", Int)
    mesh = make_mesh(locations, ["east_km", "north_km"]; mesh = (nodes, triangles), id_col)
    return (; locations, mesh)
end

function check(fit, key)
    summary, _ = read_table("$key-summary", Any)
    ll, sigma, kappa, range, rho, status, part, n, parameters = vec(summary)
    K, _ = read_table("$key-source")
    S, _ = read_table("$key-coefficient")
    coordinates, columns = read_table("$key-coordinates")
    report = extract_Sigma(fit; level = "column_coef")
    @test report.source.type == "spatial"
    @test report.source.grouping == "response"
    @test report.source.coordinate_columns == String.(vec(columns))
    @test report.source.coordinate_units == "as_supplied"
    @test report.source.normalization == "exact_projected_unit_diagonal"
    @test report.source.coordinates == coordinates
    @test report.rho == rho == 1
    @test report.rho_status == status
    @test String(report.part) == part
    @test report.source.kappa ≈ kappa atol=3e-5 rtol=0
    @test report.source.practical_range ≈ range atol=3e-5 rtol=0
    @test fit.sigma_eps ≈ sigma atol=3e-6 rtol=0
    @test report.K_rho ≈ K atol=3e-5 rtol=0
    @test report.source.K_column == report.K_rho
    @test diag(report.K_rho) == ones(length(report.source.labels))
    @test report.Sigma ≈ S atol=4e-5 rtol=0
    @test kron(report.K_rho, report.Sigma) ≈ kron(K, S) atol=5e-5 rtol=0
    @test loglikelihood(fit) ≈ ll atol=1e-7 rtol=0
    @test nobs(fit) == n
    @test GLLVModels.dof(fit) == parameters
    rows, _ = read_table("$key-predictions", Any)
    expected = Dict((String(r[1]), String(r[2])) => Float64(r[3]) for r in eachrow(rows))
    predictions = predict(fit)
    @test length(predictions.est) == length(expected)
    @test all(isapprox(est, expected[(unit, response)]; atol = 6e-6, rtol = 0)
        for (unit, response, est) in zip(predictions.unit, predictions.response, predictions.est))
    return report
end

@testset "Pinned Gaussian spatial response coefficients on a labelled mesh" begin
    long = long_table("long")
    full = :(value ~ 1 + spatial_coef(1 + moisture | response, mesh = mesh))
    long_cases = (
        ("full", full),
        ("diagonal", :(value ~ 1 + spatial_coef(1 + moisture || response, mesh = mesh))),
        ("slope", :(value ~ 0 + response + spatial_coef(0 + moisture + z | response, mesh = mesh))),
        ("missing", full)
    )
    fixture = mesh_fixture("long"; permuted = true)
    mesh = fixture.mesh
    @test mesh.id_col == "response"
    @test mesh.row_labels == fixture.locations.response
    reference_projector, _ = read_table("long-projector")
    @test Matrix(mesh.A_st) ≈ reverse(reference_projector; dims = 1) atol=1e-12 rtol=0
    for (key, formula) in long_cases
        @testset "$key" begin
            data = key == "missing" ? long_table("missing") : long
            control = key == "missing" ? miss_control(response = "include") : miss_control()
            fit = gllvm(formula, data; unit = "unit", response = "response",
                        kernel_env = (; mesh), missing = control)
            check(fit, key)
        end
    end
    w = mesh_fixture("wide")
    labels = w.locations.response
    wide_projector, _ = read_table("wide-projector")
    @test Matrix(w.mesh.A_st) ≈ wide_projector atol=1e-12 rtol=0
    table, headers = read_table("wide-rows", Any)
    wide = NamedTuple{Tuple(Symbol.(vec(headers)))}(
        (String.(table[:, 1]), (Float64.(column) for column in eachcol(table[:, 2:end]))...))
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    wide_formula = :($lhs ~ 0 + pathway + moisture & pathway + spatial_coef(1 + moisture || response, mesh = mesh))
    column_data = (; response = labels, pathway = w.locations.pathway)
    fit = gllvm(wide_formula, wide; unit = "unit", column_data, kernel_env = (; mesh = w.mesh))
    check(fit, "wide")

    term = spatial_coef(:(1 + moisture | response), mesh)
    source = GLLVModels._response_spatial_source(term, sort(mesh.row_labels))
    model(eta) = GLLVModels._response_spatial_kernel(source, eta)
    eta, step = 0.8, 1e-5
    analytic = reshape(ForwardDiff.derivative(x -> vec(model(x)), eta), size(model(eta)))
    central = (model(eta + step) - model(eta - step)) / (2step)
    @test analytic ≈ central atol=2e-8 rtol=0
    @test all(iszero, diag(analytic))

    unlabelled = mesh_fixture("long"; id_col = nothing).mesh
    @test unlabelled.row_labels === nothing
    @test_throws ArgumentError gllvm(full, long; kernel_env = (; mesh = unlabelled))
    @test_throws ArgumentError gllvm(full, long; kernel_env = (; mesh), kernel_labels = mesh.row_labels)
    invalid = :(value ~ 1 + spatial_coef(1 + moisture | response, mesh = mesh, rho = 0.5))
    @test_throws ArgumentError gllvm(invalid, long; kernel_env = (; mesh))
end

end
