using GLLVModels, Test

# A prior-table selector column (`dpar`, `group`, `scale`, `trait`, `kernel`) that held a number,
# for example `trait = 2` for the second trait, reached `String(::Int64)` and surfaced as a
# MethodError that named neither the row nor the column. It is now an ArgumentError that does.

@testset "prior table: a non-name selector is an ArgumentError naming the row and column" begin
    parse_rows = GLLVModels._parse_gllvm_prior_rows
    base = (prior = "normal(0, 1)", class = "fixef", coef = "all")
    for (name, value) in ((:dpar, 1), (:group, 3), (:scale, 1.5), (:trait, 2), (:kernel, 1), (:trait, true))
        row2 = merge((prior = "gamma(1, 2)", class = "unique_variance", coef = ""), NamedTuple{(name,)}((value,)))
        err = try parse_rows([base, row2]); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("prior_table row 2", err.msg)
        @test occursin("`$name` must be a string or Symbol", err.msg)
    end
    # a column-oriented table takes the same path
    err = try parse_rows((prior = ["normal(0, 1)"], class = ["fixef"], coef = ["all"], group = [7])); nothing catch e; e end
    @test err isa ArgumentError && occursin("`group`", err.msg)

    # names given as String or Symbol parse as before, and absent or missing selectors take the class default
    rows = parse_rows([
        (prior = "normal(0, 1)", class = "fixef", coef = "all", dpar = :mu, scale = "link"),
        (prior = "gamma(1, 2)", class = :unique_variance, coef = "", trait = :t2, kernel = "phy"),
        (prior = "gamma(1, 2)", class = "residual_sd", coef = "(Intercept)", scale = missing),
    ])
    @test length(rows) == 3
    @test rows[1].dpar == "mu" && rows[1].scale == "link" && rows[1].group == ""
    @test rows[2].trait == "t2" && rows[2].kernel == "phy" && rows[2].scale == "natural_sd"
    @test rows[3].dpar == "sigma" && rows[3].scale == ""
end
