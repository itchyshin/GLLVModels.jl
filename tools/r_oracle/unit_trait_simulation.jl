using DelimitedFiles, GLLVModels, Random, Test

root = only(ARGS)
read_ref(name) = first(readdlm(joinpath(root, "$name.tsv"), '\t', Any; header=true))

function check_simulation(sim, name)
    ref = read_ref("$name-data")
    data = sim.data
    @test keys(data) == (:unit, :observation, :trait, :value, :unit_observation)
    @test data.unit == ref[:, 1]
    @test data.observation == ref[:, 2]
    @test data.trait == ref[:, 3]
    @test data.unit_observation == ref[:, 5]
    gap = maximum(abs, data.value .- Float64.(ref[:, 4]))
    println("$name: $(length(data.value)) rows, maximum absolute gap $gap")
    @test gap < 2e-14
    truth_ref = read_ref("$name-truth")
    @test keys(sim.truth) == (:alpha, :Lambda_B, :Lambda_W, :psi_B, :psi_W, :sigma2_eps)
    for (field, value) in pairs(sim.truth)
        selected = truth_ref[:, 1] .== string(field)
        if value === nothing
            @test !any(selected)
        else
            oracle = Float64.(truth_ref[selected, 2])
            coefficients = value isa Real ? [value] : vec(value)
            @test maximum(abs, coefficients .- oracle) < 2e-14
        end
    end
end

@testset "Public two-level simulator against pinned R" begin
    Random.seed!(741)
    expected = rand()
    Random.seed!(741)

    check_simulation(simulate_unit_trait(; r_compat=true, seed=917), "default")
    dims = (; n_units=12, n_obs_per_unit=3, n_traits=3)
    B = [0.7 0.1; -0.3 0.2; 0.4 0.3]
    W = reshape([0.1, -0.55, 0.2], :, 1)
    alpha = [-1.0, 0.5, 2.0]
    options = (; dims..., alpha, Lambda_B=B, Lambda_W=W, psi_B=[0.0, 0.1],
               psi_W=0.25, sigma2_eps=[0.0, 0.3, 0.75], r_compat=true, seed=917)
    structured = simulate_unit_trait(; options...)
    check_simulation(structured, "structured")
    @test simulate_unit_trait(; options...) == structured
    @test size(structured.truth.Lambda_B) == (3, 2)
    @test size(structured.truth.Lambda_W) == (3, 1)
    @test structured.truth.sigma2_eps == [0.0, 0.3, 0.75]
    @test structured.data.unit_observation[82] == "10_1"
    @test reshape(structured.data.value, 3, :)[1, 28] == structured.data.value[82]

    check_simulation(simulate_unit_trait(; dims..., alpha, sigma2_eps=0, r_compat=true, seed=917),
                     "zero")
    mixed = (; dims..., Lambda_W=W, psi_W=[0.25, 0.0], r_compat=true, seed=-17)
    scalar = simulate_unit_trait(; mixed..., sigma2_eps=0.3)
    check_simulation(scalar, "mixed")
    length_one = simulate_unit_trait(; mixed..., sigma2_eps=[0.3])
    @test length_one.data == scalar.data
    @test length_one.truth.sigma2_eps == [0.3]
    @test rand() == expected

    for defaults in ((; n_units=0), (; n_obs_per_unit=0), (; n_traits=0),
                     (; n_traits=3, sigma2_eps=[0.2, 0.3]), (; n_traits=3, alpha=[1.0, 2.0]),
                     (; n_traits=3, Lambda_B=zeros(2, 1)))
        @test_throws ArgumentError simulate_unit_trait(; defaults..., r_compat=true, seed=917)
    end
    @test_throws ArgumentError simulate_unit_trait(; r_compat=true, seed=typemin(Int32))
    @test_throws ArgumentError simulate_unit_trait(; seed=917)
    @test_throws ArgumentError simulate_unit_trait(MersenneTwister(8); r_compat=true, seed=917)
    @test_throws ArgumentError simulate_unit_trait(; sigma2_eps=[0.2, 0.3])
end
