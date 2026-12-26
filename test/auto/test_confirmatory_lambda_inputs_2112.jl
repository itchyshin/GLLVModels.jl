using GLLVModels, Test

# More ways to write a `confirmatory_lambda` call (refs #1649, refs #2112): a species without a
# group, R's argument order, symbols as names, and `:auto` for R's `anchors = NULL`.
@testset "confirmatory_lambda: missing group, positional arguments, symbols, :auto" begin
    species = ["a1", "a2", "b1", "b2", "x"]
    group = ["A", "A", "B", "B", "C"]
    lo = (A = 1, B = 2)
    M = confirmatory_lambda(species, group, 2; loads_on = lo)

    # A missing group matches no group in `loads_on`, so the species is free on every axis.
    Mm = confirmatory_lambda(species, ["A", "A", "B", "B", missing], 2; loads_on = lo)
    @test isequal(Mm, M)
    @test all(isnan, Mm[5, :])
    Mm1 = confirmatory_lambda(species, ["A", missing, "B", "B", "C"], 2; loads_on = lo,
                              anchors = nothing)
    @test all(isnan, Mm1[2, :])
    @test Mm1[1, 1] == 1 && Mm1[3, 2] == 1
    # Not even a group called "missing".
    @test_logs (:warn, r"no matching species") match_mode = :any confirmatory_lambda(
        ["a", "b"], ["A", missing], 1; loads_on = ["A" => 1, "missing" => 1])
    # Only the first member of the group is missing: the auto anchor moves to the next one.
    Mm2 = confirmatory_lambda(species, [missing, "A", "B", "B", "C"], 2; loads_on = lo,
                              anchors = :auto)
    @test all(isnan, Mm2[1, :])
    @test Mm2[2, 1] == 1

    # Group codes can be numbers in `group`, in `loads_on` or in both; 1, 1.0 and "1" are one group.
    for g in ([1, 1, 2, 2, 3], [1.0, 1.0, 2.0, 2.0, 3.0], [1.0, 1.0, 2.0, 2.0, missing],
              ["1", "1", "2", "2", "3"], Any[1, 1.0, "2", Symbol("2"), 3]),
        l in (["1" => 1, "2" => 2], [1 => 1, 2 => 2], [1.0 => 1, 2.0 => 2], Dict(1 => 1, 2 => 2))
        @test isequal(confirmatory_lambda(species, g, 2; loads_on = l), M)
    end
    @test isequal(confirmatory_lambda(species, [1.5, 1.5, 2.5, 2.5, 3.0], 2;
                                      loads_on = [1.5 => 1, "2.5" => 2]), M)
    # The same group written in two ways is a duplicate.
    @test_throws ArgumentError confirmatory_lambda(species, [1, 1, 2, 2, 3], 2;
                                                   loads_on = [1 => 1, "1" => 2])
    # Codes that are not names or numbers are refused, not left without a constraint.
    @test_throws ArgumentError confirmatory_lambda(["a", "b"], [true, false], 1; loads_on = ["TRUE" => 1])
    @test_throws ArgumentError confirmatory_lambda(["a", "b"], ["A", nothing], 1; loads_on = ["A" => 1])
    @test_throws ArgumentError confirmatory_lambda(["a", "b"], ["A", "A"], 1; loads_on = [missing => 1])

    # R's argument order.
    Ma = confirmatory_lambda(species, group, 2; loads_on = lo, anchors = ["a2", "b1"])
    @test isequal(confirmatory_lambda(species, group, 2, lo), M)
    @test isequal(confirmatory_lambda(species, group, 2, lo; anchors = ["a2", "b1"]), Ma)
    @test isequal(confirmatory_lambda(species, group, 2, lo, ["a2", "b1"]), Ma)
    @test isequal(confirmatory_lambda(species, group, 2, lo, ["a2", "b1"], ["wet", "dry"]), Ma)
    @test_throws ArgumentError confirmatory_lambda(species, group, 2, lo, missing, ["wet"])

    # Symbols name species, groups and anchors.
    @test isequal(confirmatory_lambda(Symbol.(species), Symbol.(group), 2, lo, [:a2, :b1]), Ma)
    @test_throws ArgumentError confirmatory_lambda([:a, "a"], ["A", "A"], 1, (A = 1,))
    @test_throws ArgumentError confirmatory_lambda([1, 2], ["A", "A"], 1, (A = 1,))

    # With one axis a single symbol names the anchor, as a single string does.
    M1 = confirmatory_lambda([:a, :b], ["A", "A"], 1, (A = 1,), :b)
    @test isequal(M1, confirmatory_lambda(["a", "b"], ["A", "A"], 1, (A = 1,), "b"))
    @test isnan(M1[1, 1]) && M1[2, 1] == 1
    @test_throws ArgumentError confirmatory_lambda([:a, :b], ["A", "A"], 1, (A = 1,), :none)

    # `:auto` is `nothing`.
    @test isequal(confirmatory_lambda(species, group, 2, lo, :auto),
                  confirmatory_lambda(species, group, 2; loads_on = lo, anchors = nothing))
    @test_throws ArgumentError confirmatory_lambda(species, group, 2, lo, :none)
end
