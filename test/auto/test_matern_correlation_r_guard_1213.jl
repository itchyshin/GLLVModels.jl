using Test
using GLLVModels

# matern_correlation checked κ and ν but not the separation r: a negative r
# died in SpecialFunctions with a DomainError, r = Inf with an AmosException,
# and r = NaN silently returned NaN. All must be a clean ArgumentError.
@testset "matern_correlation rejects a negative or non-finite r" begin
    for r in (-1.0, -0.5, NaN, Inf)
        err = try
            matern_correlation(r, 2.0)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin("finite, non-negative separation", sprint(showerror, err))
    end
    @test matern_correlation(0.0, 2.0) == 1.0
    @test matern_correlation(0.5, 2.0) ≈ 0.6019072301972346
end
