using GLLVModels, Test

# The starting values of fit_gaussian_column_coef. The covariance entries were written into
# a copy of the start vector, so each start held whatever was in memory: the same call could
# fit, stop on "did not find a finite optimum", or stop on a line-search AssertionError.

@testset "column_coef starting values" begin
    n, p = 20, 4
    x = [sin(1.7i) for i in 1:n]
    noise = [sin(1.3i + 2.1t * i + t) for t in 1:p, i in 1:n]
    Y = 0.25 .+ [0.3, -0.2, 0.5, -0.1] .+ [-0.7, 0.2, 0.9, -0.4] * x' .+ 0.2 .* noise

    # Fill recently freed memory of the start vector's size with values that are bad starts.
    dirty(len) = (foreach(v -> fill(v, len), repeat([NaN, 800.0, -30.0], 200)); GC.gc(false))

    @testset "the same call gives the same fit: $bar" for bar in (:(1 + x | trait), :(0 + x || trait))
        term = column_coef(bar)
        len = bar == :(1 + x | trait) ? 5 : 3
        runs = map(1:60) do _
            dirty(len)
            try
                fit = fit_gaussian_column_coef(Y, x, term)
                (fit.loglik, fit.iterations, fit.converged)
            catch err
                (sprint(showerror, err), 0, false)
            end
        end
        @test length(unique(runs)) == 1
        @test runs[1][3]
    end

    # With almost no residual variation the likelihood is not finite at some trial points.
    # The line search must not end the fit with an AssertionError there; if no start
    # succeeds, the message says what to check.
    @testset "almost no residual variation" begin
        stops = 0
        for s in 1:60
            m, q = (5, 10, 20)[mod1(s, 3)], 2 + mod(s, 3)
            z = 10.0^(mod(s, 7) - 3) .* [sin(1.7i + s) for i in 1:m]
            a = [cos(2.3t + s) for t in 1:q]
            b = [sin(3.1t + 2s) for t in 1:q]
            e = [sin(1.3i + 2.1t * i + t + s) for t in 1:q, i in 1:m]
            W = 10.0^(mod(s, 8) - 3) .* (a .+ b * (z ./ maximum(abs, z))' .+ 10.0^(-3 - mod(s, 4)) .* e)
            try
                fit_gaussian_column_coef(W, z, column_coef(:(1 + x | trait)))
            catch err
                clear = err isa ArgumentError && occursin("every starting value", err.msg)
                clear || (stops += 1)
            end
        end
        @test stops == 0
    end
end
