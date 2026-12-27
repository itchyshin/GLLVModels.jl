using Test
using GLLVModels

# spatial_cov checked that range and sill are positive and nugget is
# non-negative, but not that coords, sill or nugget are finite: a NaN or Inf
# coordinate gave NaN covariances, and sill = Inf or nugget = Inf gave Inf
# entries, all returned as a Symmetric matrix without an error.
@testset "spatial_cov rejects non-finite coords, sill and nugget" begin
    good = [0.0 0.0; 1.0 0.0; 0.0 1.0]
    cases = (
        (coords = [NaN 0.0; 1.0 0.0; 0.0 1.0], kw = (;), msg = "coords must be finite"),
        (coords = [0.0 0.0; Inf 0.0; 0.0 1.0], kw = (;), msg = "coords must be finite"),
        (coords = good, kw = (sill = Inf,), msg = "sill must be finite"),
        (coords = good, kw = (nugget = Inf,), msg = "nugget must be finite"),
    )
    for c in cases
        err = try
            spatial_cov(c.coords; range = 1.0, c.kw...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin(c.msg, sprint(showerror, err))
    end
    C = spatial_cov(good; range = 1.0)
    @test all(isfinite, C)
    @test C[1, 2] ≈ exp(-1.0)
end
