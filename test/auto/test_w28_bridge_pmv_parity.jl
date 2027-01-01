module W28BridgePmvParityTests

using Test, Random
import GLLVModels as G

# Exercise the bridge boundary without compiling the optimiser or Wald Hessian.
function options(pairs...)
    raw = Dict{Any,Any}(:species_id => Int32[2, 1, 2])
    for (key, value) in pairs
        raw[key] = value
    end
    return G._bridge_pmv_options(raw, 3, 2)
end

@testset "Multivariate precision bridge inputs" begin
    rng = Random.Xoshiro(2801)
    y = randn(rng, Float32, 2, 3)
    Y, d = G._bridge_pmv_response(y, :Normal, 2.0)
    @test Y isa Matrix{Float64}
    @test Y == y
    @test d === 2
    @test G._bridge_pmv_response(view(y, :, :), " Gaussian ", 1) == (Y, 1)
    @test G._bridge_pmv_response(y, :gaussian, true) == (Y, 1)
    for rank in (false, 0, 3, 1.5, NaN, Inf, "1", missing)
        @test_throws ArgumentError G._bridge_pmv_response(y, :gaussian, rank)
    end
    for family in (nothing, :poisson, 1, ["gaussian"])
        @test_throws ArgumentError G._bridge_pmv_response(y, family, 1)
    end
    for bad in (vec(y), zeros(0, 3), zeros(2, 1), [1 missing], [1 "2"],
                [1 NaN], [1 Inf], [1 big"1e400"])
        @test_throws ArgumentError G._bridge_pmv_response(bad, :normal, 1)
    end
end

@testset "Option types, bounds and confidence levels" begin
    @test_throws ArgumentError options(42 => "value")
    @test_throws ArgumentError options("species_id" => [1, 2, 1])
    for key in (:mode, :phylo_model, :residual_mode, :ci_method)
        @test_throws ArgumentError options(key => missing)
        @test_throws ArgumentError options(key => [:wald])
    end
    for ids in (trues(3), Any[1, true, 2], [1, 2, big(2)^100], [1.0, 2.0, 1.0])
        @test_throws ArgumentError options(:species_id => ids)
    end
    @test options(:iterations => 0.0).iterations === 0
    @test options(:iterations => typemax(Int)).iterations === typemax(Int)
    for bad in (true, -1, 1.5, Inf, big(typemax(Int)) + 1, 1e100)
        @test_throws ArgumentError options(:iterations => bad)
    end
    for bad in (true, big"1e-400", big"1e400", NaN, -1)
        @test_throws ArgumentError options(:g_tol => bad)
    end
    for bad in (0, 1, NaN, missing, big"1e-400", 1 - big"1e-30")
        @test_throws ArgumentError options(:ci_level => bad)
    end
    @test G._bridge_pmv_ci_method(:NONE) == "none"
    @test G._bridge_pmv_ci_method(" Wald ") == "wald"
    @test_throws ArgumentError G._bridge_pmv_ci_method(:profile)
    @test_throws ArgumentError G._bridge_pmv_ci_method("bootstrap")
    for bad in (1, zeros(2, 2), [missing], [Inf], [big"1e400"])
        @test_throws ArgumentError options(:start => bad)
    end
end

@testset "Fitter keyword forwarding and mean design labels" begin
    start = zeros(7)  # two means, two loadings, two unique SDs, one shared SD
    opt = options(:phylo_model => :multivariate, "mode" => :ExplicitUnique,
        :residual_mode => " Shared ", :coefficient_names => (:intercept, "slope"),
        :iterations => 3.0, :start => start, :g_tol => 1e-4,
        :ci_method => :Wald, :ci_level => 0.9)
    @test opt.ci_method == "wald" && opt.ci_level == 0.9
    X = hcat(ones(6), 1:6)
    for design in (nothing, X, reshape(X, 2, 3, 2))
        kw = G._bridge_pmv_fit_kwargs(opt, 2, 1, design)
        @test kw.X === design
        @test kw.rank == 1 && kw.mode === :explicitunique && kw.residual_mode === :shared
        @test kw.species_id == [2, 1, 2] && kw.species_id isa Vector{Int}
        @test kw.coefficient_names == [:intercept, "slope"]
        @test kw.start == start && kw.iterations === 3 && kw.g_tol == 1e-4
    end
    @test G._bridge_pmv_fit_kwargs(options(), 2, 1, X).coefficient_names === nothing
    for bad in ("scalar", ["a", :a], ["", "b"], [1, 2])
        @test_throws ArgumentError options(:coefficient_names => bad)
    end
    for bad in (ones(6), ones(6, 1), ones(2, 3, 3))
        @test_throws ArgumentError G._bridge_pmv_fit_kwargs(opt, 2, 1, bad)
    end
end

end
