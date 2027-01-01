using Test, GLLVModels

# Issue #1049: a bare `catch` turns Ctrl-C (`InterruptException`) into the
# sentinel or `nothing` of an ordinary failure. These catches now rethrow the
# interrupt first.

# A finite 2 x 2 matrix whose solve raises the interrupt.
struct InterruptingSolve1049 <: AbstractMatrix{Float64} end
Base.size(::InterruptingSolve1049) = (2, 2)
Base.getindex(::InterruptingSolve1049, i::Int, j::Int) = i == j ? 1.0 : 0.0
Base.:\(::InterruptingSolve1049, ::Vector{Float64}) = throw(InterruptException())

# Bare `catch` blocks in an expression tree (`try ... finally` has none).
function _bare_catches_1049!(hits, ex, line, file)
    ex isa LineNumberNode && return ex.line
    ex isa Expr || return line
    ex.head === :try && ex.args[2] === false && ex.args[3] !== false &&
        push!(hits, "$file:$line")
    l = line
    for a in ex.args
        l = _bare_catches_1049!(hits, a, l, file)
    end
    return line
end

# The files this change covers. The other bare catches in src/ are replaced by
# separate work on the same issue (and on #774), which carries its own tests.
const FILES_1049 = [
    "bootstrap_sigma_r.jl",
    "coevolution_glm.jl",
    "diagnostics.jl",
    "fit_random_effects.jl",
    "grouped_fit.jl",
    "grouped_nongaussian_fit.jl",
    "joint_phylo_grouped_gaussian.jl",
    "loading_profile_confirmatory_internal.jl",
    "missing_predictor_multi.jl",
    "missing_predictor_poisson.jl",
    "ordination_uncertainty.jl",
    "phylo_beta_xlv.jl",
    "phylo_binomial_xlv.jl",
    "phylo_gamma_xlv.jl",
    "phylo_glm.jl",
    "phylo_nb_xlv.jl",
    "phylo_ordinal_xlv.jl",
    "phylo_poisson_xlv.jl",
    "postfit_tables.jl",
    "psi_sd_prior.jl",
    "re_sd.jl",
    "relaxed_clock.jl",
    "unit_latent_unique.jl",
]

@testset "bare catch rethrows InterruptException (#1049)" begin
    @testset "no bare catch left (parsed source)" begin
        probe = String[]
        _bare_catches_1049!(probe, Meta.parseall("try f() catch; 1 end"), 0, "probe")
        @test length(probe) == 1
        hits = String[]
        for file in FILES_1049
            path = joinpath(pkgdir(GLLVModels), "src", file)
            _bare_catches_1049!(hits, Meta.parseall(read(path, String)), 0, file)
        end
        @test hits == String[]
    end

    @testset "behaviour: a guarded solve passes the interrupt on" begin
        M = InterruptingSolve1049()
        @test_throws InterruptException GLLVModels._safe_solve_xs(M, [1.0, 1.0])
    end

    @testset "behaviour: a further interrupt does not leave workers running" begin
        gate = Channel{Nothing}(1)
        worker = @async take!(gate)
        caller = @async GLLVModels._drain_tasks([worker])
        yield()
        for _ in 1:2
            istaskdone(caller) || schedule(caller, InterruptException(); error = true)
            yield()
        end
        @test !istaskdone(caller)
        put!(gate, nothing)
        wait(caller)
        @test istaskdone(worker)
    end
end
