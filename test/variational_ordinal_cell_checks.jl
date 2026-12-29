using SpecialFunctions: erfc

@testset "Unfloored ordinal probit quadrature and spacing scores" begin
    GL = GLLVModels
    nodes, weights = GL._gauss_hermite(7)
    setprecision(256) do
        Φ(x) = erfc(-x / sqrt(big(2))) / 2
        function reference(y, coordinates)
            μ, v = coordinates[1:2]
            cuts = vcat(big(0), cumsum(exp.(coordinates[3:end])))
            scale = sqrt(2max(v, big"1e-12"))
            function node(η)
                y == 1 && return log(Φ(cuts[1] - η))
                y > length(cuts) && return log(Φ(η - cuts[end]))
                lower, upper = cuts[y-1] - η, cuts[y] - η
                return lower + upper > 0 ? log(Φ(-lower) - Φ(-upper)) : log(Φ(upper) - Φ(lower))
            end
            return sum(w * node(μ + scale*x) for (x,w) in zip(nodes, weights)) / sqrt(big(π))
        end
        function score(y, coordinates, i)
            change = zeros(BigFloat, length(coordinates))
            change[i] = big"1e-20"
            return (reference(y, coordinates + change) - reference(y, coordinates - change)) /
                   (2change[i])
        end
        for (y, μ, v, spacings) in (
            (1, 60.0, 0.11, [0.0]),
            (2, 61.0, 0.31, [0.0]),
            (2, -62.0, 0.28, [0.0]),
            (4, -60.0, 0.13, [0.0, -0.2]),
            (3, 0.4, 0.38, [-0.1, 0.3]),
            (3, -0.2, 0.19, [0.1, -8.0]),
            (2, 0.2, 1e-15, [-0.6]),
            (2, -1.7, 0.38, Float64[]),
            (1, 1.7, 0.38, Float64[]),
        )
            value, dμ, dv, dspace = GL._va_ordinal_cell(spacings, y, μ, v, nodes, weights)
            coords = BigFloat[μ; v; spacings]
            @test value ≈ reference(y, coords) rtol=2e-10 atol=2e-10
            @test [dμ; dv; dspace] ≈ [score(y, coords, i) for i in eachindex(coords)] rtol=2e-9 atol=2e-9
            @test length(dspace) == length(spacings)
        end
    end
end

@testset "Ordinal variational category admission is silent" begin
    setup = @test_logs min_level=Base.CoreLogging.Info GLLVModels._va_fit_family(
        ordinal_probit(), [1 2 1; 1 3 3], nothing)
    @test setup.offsets == [0, 0, 1]
end
