using Test

# Docs check for #1202: the gllvmtmb-parity convention table must name the gllvm 2.0.15
# defaults that change the model (binomial/beta probit link, scale.X, fourth-corner
# trait standardisation, fixed Tweedie power, no Laplace for ordinal).
@testset "docs: gllvm default-change rows in gllvmtmb-parity.md (#1202)" begin
    page = read(joinpath(@__DIR__, "..", "..", "docs", "src", "gllvmtmb-parity.md"), String)
    i = findfirst("**convention differences**", page)
    @test i !== nothing
    if i !== nothing
        # Only the convention table counts: the page repeats several of these defaults
        # further down ("Reproducing a CRAN `gllvm` fit"), so stop at the next heading.
        j = findnext("\n#", page, last(i))
        section = j === nothing ? page[first(i):end] : page[first(i):prevind(page, first(j))]
        rows = join(filter(startswith("|"), split(section, '\n')), '\n')
        @test !isempty(rows)
        for needle in ("`link = \"probit\"`", "`scale.X = TRUE`", "`fit\$TR`", "`Power = 1.1`", "cannot yet handle ordinal")
            @test occursin(needle, rows)
        end
        @test occursin("`LogitLink()`", rows)
    end
end
