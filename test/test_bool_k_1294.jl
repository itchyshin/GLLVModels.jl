using Test, GLLVModels, Distributions, Random

@testset "fit_gllvm: refuse Bool for K and num_lv (refs #1294)" begin
    rng = MersenneTwister(11)
    Y = Float64.(rand(rng, Poisson(3), 12, 4))
    for K in (true, false)
        err = try
            fit_gllvm(Y; family = Poisson(), K = K)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Bool", err.msg)
        @test occursin("K", err.msg)
    end
    err = try
        fit_gllvm(Y; family = Poisson(), num_lv = true, K = nothing)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Bool", err.msg)
    families = fill(Poisson(), size(Y, 1))
    err = try
        fit_gllvm(Y; family = families, K = true)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Bool", err.msg)

    # Multinomial's early return in `_check_K_argument` used to run before the
    # Bool gate. `Bool <: Integer` and `false == 0`, so `K = false` / `num_lv =
    # false` reached the fit, and `true` threw the no-LV message instead.
    # A per-column family vector uses the same gate on `first(family)`.
    thrown(f) = try
        f()
        nothing
    catch e
        e
    end
    function same_bool_error(err, ref)
        @test err isa ArgumentError
        @test ref isa ArgumentError
        if err isa ArgumentError && ref isa ArgumentError
            @test err.msg == ref.msg
        end
    end
    Ym = reshape(Int[1, 2, 3, 1, 2, 3, 1, 2, 3], 1, 9)
    mn = GLLVModels.Multinomial()
    for K in (true, false)
        same_bool_error(
            thrown(() -> fit_gllvm(Ym; family = mn, K = K)),
            thrown(() -> fit_gllvm(Y; family = Poisson(), K = K)))
    end
    for num_lv in (true, false)
        same_bool_error(
            thrown(() -> fit_gllvm(Ym; family = mn, num_lv = num_lv)),
            thrown(() -> fit_gllvm(Y; family = Poisson(), num_lv = num_lv)))
    end
    mn_cols = fill(mn, size(Ym, 1))
    pois_cols = fill(Poisson(), size(Ym, 1))
    for K in (true, false)
        same_bool_error(
            thrown(() -> fit_gllvm(Ym; family = mn_cols, K = K)),
            thrown(() -> fit_gllvm(Ym; family = pois_cols, K = K)))
    end
    for num_lv in (true, false)
        same_bool_error(
            thrown(() -> fit_gllvm(Ym; family = mn_cols, num_lv = num_lv)),
            thrown(() -> fit_gllvm(Ym; family = pois_cols, num_lv = num_lv)))
    end
end
