using Test

# Docs check for #1226: the mixed-family section of gllvmtmb-parity.md and the
# fit_mixed_gllvm docstring must say that each Gaussian trait gets its own SD
# (gllvmTMB: one shared sigma_eps), that logLik / df / aic / bic are not expected to
# match, and that the sign of the aic difference is not fixed. Each check is scoped to
# the one paragraph, and the old wording (a higher aic / "not comparable") is rejected.
_para(text, start) = begin
    i = findfirst(start, text)
    i === nothing && return nothing
    j = findnext("\n\n", text, last(i))
    text[first(i):(j === nothing ? lastindex(text) : first(j))]
end

@testset "docs: mixed-family per-trait Gaussian sigma (#1226)" begin
    root = joinpath(@__DIR__, "..", "..")
    page = read(joinpath(root, "docs", "src", "gllvmtmb-parity.md"), String)
    src = read(joinpath(root, "src", "families", "mixed.jl"), String)
    paras = (
        parity = _para(page, "Gaussian traits differ from gllvmTMB here."),
        docstring = _para(src, "Each `Normal()` trait carries its own residual SD"),
    )
    for (name, p) in pairs(paras)
        @test p !== nothing
        p === nothing && continue
        flat = replace(p, r"\s+" => " ")
        @test occursin("`sigma_eps`", flat)
        @test occursin("not expected to match", flat)
        @test occursin("`logLik`, `df`, `aic` and `bic`", flat)
        @test occursin(r"sign of the `aic` difference is\s+not fixed", flat)
        @test !occursin("not comparable", flat)
        @test !occursin("is higher", flat)
        @test !occursin("is the higher", flat)
    end
    flat = replace(paras.parity, r"\s+" => " ")
    @test occursin("one SD per Gaussian trait", flat)
    @test occursin("minus 1) more parameters", flat)
end
