using Test
using GLLVModels

# profile_ci_variance must reject a level outside (0, 1). Before the guard,
# level = 0 or 1 returned a meaningless interval silently (level = 1 gave an
# upper bound near 1.3e8), and 1.5, -0.1 or NaN died inside Distributions.
@testset "profile_ci_variance rejects level outside (0, 1)" begin
    refit = v -> -20.0 - (v - 0.3)^2 / 2
    for lvl in (0.0, 1.0, 1.5, -0.1, NaN)
        err = try
            profile_ci_variance(refit, 0.3, -20.0; level = lvl, tol = 1e-6, maxit = 50)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin("level must be in (0, 1)", sprint(showerror, err))
    end
    ci = profile_ci_variance(refit, 0.3, -20.0; level = 0.95, tol = 1e-8, maxit = 200)
    @test ci.level == 0.95
    @test ci.upper > 0.3
end
