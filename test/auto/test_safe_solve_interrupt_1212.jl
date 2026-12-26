# The inner Laplace solve `_safe_solve` turns a failed factorization into
# `nothing` (graceful stop), but must not swallow InterruptException (Ctrl-C).
# Only the solve is tested: the catches in the fit objectives can still swallow it.
using Test
using GLLVModels
using LinearAlgebra

struct _SafeSolveInterruptMatrix end
struct _SafeSolveFailMatrix end
Base.:\(::_SafeSolveInterruptMatrix, b::AbstractVector) = throw(InterruptException())
Base.:\(::_SafeSolveFailMatrix, b::AbstractVector) = throw(SingularException(1))

@testset "_safe_solve rethrows InterruptException" begin
    b = [1.0, 2.0]
    @test GLLVModels._safe_solve([2.0 0.0; 0.0 4.0], b) ≈ [0.5, 0.5]
    @test GLLVModels._safe_solve([1.0 1.0; 1.0 1.0], b) === nothing
    @test GLLVModels._safe_solve(_SafeSolveFailMatrix(), b) === nothing
    @test_throws InterruptException GLLVModels._safe_solve(_SafeSolveInterruptMatrix(), b)
end
