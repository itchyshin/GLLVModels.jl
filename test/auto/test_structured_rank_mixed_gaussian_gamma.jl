using GLLVModels, LinearAlgebra, Test

@testset "Gaussian and Gamma fixed rank likelihood" begin
    G = GLLVModels
    p, n = 5, 6
    families = [G.Normal(), G.Gamma(1.7, 1.0), G.Normal(),
                G.Gamma(3.8, 1.0), G.Gamma(6.2, 1.0)]
    family = G._mixed_rank_response(families, p)
    @test G._rank_dispersion_count(family, p) == 4
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Poisson(), G.Gamma()], 3)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Exponential(), G.Gamma()], 3)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.NegativeBinomial(1.0, 0.5)], 2)

    Y = [ 0.47  0.61 -0.21  1.08 -0.30  0.02;
          2.90  1.16  4.20  2.10  0.57  1.48;
         -0.77  0.31  0.16 -0.04 -0.55  0.52;
          1.54  3.33  2.15  2.82  0.80  3.92;
          2.26  1.31  2.71  3.14  1.82  1.03]
    mask = trues(size(Y))
    mask[1, 1] = mask[4, 2] = mask[2, 6] = false
    groups = repeat(1:3; inner=2)
    sources = [SourceCovariance([0.65^abs(i-j) for i in 1:3, j in 1:3]; groups, name=:phy, mode=:latent, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 3, 3); groups, name=:tip, mode=:indep)]
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = G._rank_source_span(sources, projected, p)
    beta = [0.15, 0.8, -0.25, 1.10, 0.60]
    dispersion = [0.5, 1.7, 3.8, 6.2]
    theta = vcat(beta, G.pack_lambda(reshape([0.45, 0.22, -0.33, 0.21, 0.12], p, 1)),
                 log.([0.13, 0.17, 0.11, 0.16, 0.10]) ./ 2,
                 log.([0.14, 0.09, 0.19, 0.12, 0.15]) ./ 2, log.(dispersion))
    fitted = (; gaussian_sd=dispersion[1], shapes=dispersion[2:end], sizes=Float64[])
    @test G._mixed_rank_fit_dispersion(fitted) == dispersion
    @test G._structured_dispersed_cv_diagnostic(family, fitted, p) === nothing
    @test occursin("trait rows 4", G._structured_dispersed_cv_diagnostic(family,
        merge(fitted, (; shapes=[1.7, G._GAMMA_SHAPE_UPPER_WARN, 6.2])), p))
    @test occursin("Gaussian residual variance", G._structured_dispersed_cv_diagnostic(family,
        merge(fitted, (; gaussian_sd=0.0)), p))

    for observed in (nothing, G._masked_canonical_rank_data(family, Y, mask))
        cells = observed === nothing ? eachindex(Y) : observed.cells
        D = design[cells, :]
        lifted = lift[cells, :]
        y = vec(Y)[cells]
        @test exp.(G._laplace_rank_start(Y, D, sources; family, observed)[end-3:end]) ≈ dispersion
        covariance = sum(kron(K, B) for (K, B) in zip(projected, G._source_trait_covariances(sources, p, theta[p+1:end-4])))
        point = G._dispersed_rank_mode_value(family, y, ones(length(y)), D, covariance,
            beta, log.(dispersion), lifted; traits=mod1.(cells, p))
        @test point.dispersion_index == [1, 2, 1, 3, 4][mod1.(cells, p)]
        @test point.variance ≈ dispersion[1]^2
        @test point.shapes[point.gamma] ≈ [0.0, 1.7, 0.0, 3.8, 6.2][mod1.(cells[point.gamma], p)]
        objective(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, y,
            ones(length(y)), D, projected, sources, p; family, lift=lifted, observed)
        gradient = similar(theta)
        @test isfinite(objective(theta, gradient))
        for coordinate in length(theta)-3:length(theta)
            step = zeros(length(theta))
            step[coordinate] = 2e-5
            @test abs(gradient[coordinate]) > 1e-3
            @test gradient[coordinate] ≈ (objective(theta + step) - objective(theta - step)) / 4e-5 atol=1e-6 rtol=0
        end
    end

    # Iteration zero records a start without qualifying an optimized candidate.
    for selection_mask in (nothing, mask)
        result = select_lv(Y, sources; family=families, ranks=(phy=[0], tip=[0]),
            criterion=:bic, iterations=0, mask=selection_mask)
        row = only(result.attempts)
        @test row.status === :nonconverged
        @test row.nobs == (selection_mask === nothing ? length(Y) : count(selection_mask))
        @test row.npar == 19
        @test row.fit.gaussian_sd ≈ dispersion[1]
        @test row.fit.shapes ≈ dispersion[2:end]
        @test isempty(row.fit.sizes)
    end
end
