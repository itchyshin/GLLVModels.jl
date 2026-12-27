# Bare `catch` blocks in these src/ files turned any error into a fallback
# (Inf, nothing, missing, a failure record), including InterruptException
# (Ctrl-C). Each now rethrows InterruptException first; other errors take the
# same fallback as before. Behavioural checks where an interrupt can be injected,
# plus a source guard over the swept files.
using Test
using GLLVModels

struct _SweepInterruptFit end
GLLVModels._loadings(::_SweepInterruptFit) = throw(InterruptException())
struct _SweepErrorFit end
GLLVModels._loadings(::_SweepErrorFit) = error("no loadings")

@testset "interrupt-rethrow sweep: behaviour" begin
    boom(θ) = throw(InterruptException())
    bad(θ) = error("objective failed")
    @test_throws InterruptException GLLVModels._fit_objective_diagnostics([0.0], true, 1, boom)
    d = GLLVModels._fit_objective_diagnostics([0.0], true, 1, bad)
    @test d.status !== :converged
    @test_throws InterruptException GLLVModels._fit_objective_gradient(boom, [0.0])
    @test_throws InterruptException GLLVModels._anova_latent_rank(_SweepInterruptFit())
    @test ismissing(GLLVModels._anova_latent_rank(_SweepErrorFit()))
    @test_throws InterruptException GLLVModels._anova_p(_SweepInterruptFit())
    @test ismissing(GLLVModels._anova_p(_SweepErrorFit()))
end

const _SWEPT_1212 = [
    "fit_verdict.jl",
    "flag_unreliable_loadings.jl",
    "grouped_laplace.jl",
    "model_comparison.jl",
]

@testset "interrupt-rethrow sweep source guard: $f" for f in _SWEPT_1212
    lines = readlines(joinpath(pkgdir(GLLVModels), "src", f))
    # code catch sites only: `catch` starting a line, `catch [v];` one-liners, or
    # `try ... catch v` at the end of a line (docstrings that say "catch" are skipped)
    catch_re = r"(^\s*catch\b)|(\bcatch\s*(\w+\s*)?;)|(\btry\b.*\bcatch\s+\w+\s*$)"
    sites = findall(l -> occursin(catch_re, replace(l, r"#.*$" => "")), lines)
    @test !isempty(sites)
    for i in sites
        window = join(lines[i:min(i + 8, end)], "\n")
        @test occursin("InterruptException", window) || occursin(r"\brethrow\(", window)
    end
end
