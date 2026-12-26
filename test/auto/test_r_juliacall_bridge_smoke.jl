# Side effects when GLLVM_PARITY_TESTS=1: the test adds RCall and Suppressor and writes
# precompile caches in a throwaway Julia depot; the shared depot is only read. The
# Pkg.add needs network access. The libunwind preload below assumes the official Linux binary
# layout (<bindir>/../lib/julia/libunwind.so.8); on another layout nothing is
# preloaded and the R run fails (segmentation fault) rather than skips.
#
# The R-to-Julia bridge, run from R through JuliaCall (refs #1649, scorecard row
# ext_gllvm_julia_bridge). One tiny Gaussian model (5 traits x 150 units, one latent
# axis, shared residual sd) is fitted three ways in one R session and once here:
#
#   1. R  gllvm_julia_fit(Y, family = "gaussian", num.lv = 1)        (JuliaCall -> bridge_fit)
#   2. R  gllvmTMB(value ~ 0 + trait + latent(...), engine = "julia")  (formula front door)
#   3. R  gllvmTMB(same formula, engine = "tmb")                       (gllvmTMB's own engine)
#   4. Julia  GLLVModels.bridge_fit(; y, family = "gaussian", d = 1)   (this process)
#
# 1 and 2 against 4 check the transport (orientation, names, values); 3 against 4
# checks that the two engines reach the same optimum on this model.
#
# Opt-in: set GLLVM_PARITY_TESTS=1 (the gate the other live-R tests use). It skips
# when Rscript, JuliaCall or a gllvmTMB with gllvm_julia_fit() is missing.
# GLLVM_PARITY_R_LIBS, when set, is put first on R_LIBS.
#
# Two things JuliaCall needs (both measured on Totoro, 2026-12-21, R 4.6.1, JuliaCall
# 0.17.6, Julia 1.12.6, gllvmTMB 0.8.0, whose `gllvm_julia_setup()` gave neither):
#   * one resolved environment. JuliaCall loads RCall and Suppressor from the default
#     environment at start-up; activating a GLLVModels checkout afterwards mixes two
#     dependency sets and `using GLLVModels` fails to precompile. The test builds a
#     throwaway environment holding this checkout, RCall and Suppressor and starts
#     Julia in it (JULIA_PROJECT), so the later Pkg.activate changes nothing.
#   * on Linux, Julia's own libunwind preloaded into the R process (LD_PRELOAD);
#     without it R exits with a segmentation fault inside julia_setup().
# gllvmTMB 0.9.3 builds such an environment itself and stops with a message when the preload is
# missing. The test still makes its own, so that the bridge loads this checkout and nothing is
# written to the user's cache, and hands it over through option gllvmTMB.julia_project.
using Test
using GLLVModels

const _JCB_REPO = normpath(joinpath(@__DIR__, "..", ".."))
const _JCB_DEPOT = mktempdir()
const _JCB_RSCRIPT = joinpath(@__DIR__, "test_r_juliacall_bridge_smoke.R")

# Run a command with a clean Julia environment (Pkg.test sets JULIA_LOAD_PATH and
# JULIA_PROJECT for its sandbox; neither may leak into the child). Pairs in `extra`
# are applied after the two removals, so a caller can set JULIA_PROJECT again.
# Returns (process, stdout, stderr); stdout and stderr are kept apart so that the
# SKIP/OK markers are read from stdout only.
function _jcb_run(cmd::Cmd, extra::Pair...)
    # Packages this test adds go to a throwaway folder; the shared one is only read.
    depot = join(vcat(_JCB_DEPOT, DEPOT_PATH), Sys.iswindows() ? ';' : ':')
    cmd = addenv(cmd, "JULIA_LOAD_PATH" => nothing, "JULIA_PROJECT" => nothing, "JULIA_DEPOT_PATH" => depot, extra...)
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    return proc, String(take!(out)), String(take!(err))
end
# A marker counts only at the start of a stdout line.
_jcb_marker(out, m) = any(l -> startswith(l, m), eachline(IOBuffer(out)))

function _jcb_kv(path)
    d = Dict{String,String}()
    for line in eachline(path)
        k, v = split(line, ' '; limit = 2)
        d[k] = v
    end
    return d
end
_jcb_num(d, k) = parse.(Float64, split(d[k]))

@testset "R -> JuliaCall -> bridge_fit smoke (Gaussian, refs #1649)" begin
    @test isfile(_JCB_RSCRIPT)
    # Every child writes to the throwaway depot and still finds what is installed here.
    dproc, dout, _ = _jcb_run(`$(Base.julia_cmd()) --startup-file=no -e 'foreach(println, DEPOT_PATH)'`)
    @test success(dproc)
    @test split(dout, '\n'; keepempty = false) == vcat(_JCB_DEPOT, DEPOT_PATH)
    rscript = Sys.which("Rscript")
    if get(ENV, "GLLVM_PARITY_TESTS", "0") != "1"
        @test_skip "set GLLVM_PARITY_TESTS=1 with R + JuliaCall + gllvmTMB to run the bridge from R"
    elseif rscript === nothing
        @test_skip "Rscript not found"
    else
        mktempdir() do tmp
            envdir = joinpath(tmp, "env"); mkpath(envdir)
            outdir = joinpath(tmp, "out"); mkpath(outdir)
            rlibs = filter(!isempty, [get(ENV, "GLLVM_PARITY_R_LIBS", ""), get(ENV, "R_LIBS", "")])
            renv = isempty(rlibs) ? () : ("R_LIBS" => join(rlibs, ':'),)

            # Cheap prerequisite probe before building anything.
            probe = "cat(requireNamespace('JuliaCall', quietly = TRUE) && requireNamespace('gllvmTMB', quietly = TRUE) && " *
                    "exists('gllvm_julia_fit', envir = asNamespace('gllvmTMB'), inherits = FALSE))"
            pproc, pout, perr = _jcb_run(`$rscript --vanilla -e $probe`, renv...)
            if !(success(pproc) && strip(pout) == "TRUE")
                @info "R prerequisites missing; bridge smoke skipped" stdout = pout stderr = perr
                @test_skip "R needs JuliaCall and a gllvmTMB that has gllvm_julia_fit()"
                return
            end

            # One resolved environment: this checkout + what JuliaCall loads at start-up.
            build = "using Pkg; Pkg.develop(path = ARGS[1]); Pkg.add([\"RCall\", \"Suppressor\"]); " *
                    "using RCall, Suppressor, GLLVModels"
            bproc, bout, berr = _jcb_run(`$(Base.julia_cmd()) --startup-file=no --project=$envdir -e $build $_JCB_REPO`, renv...)
            success(bproc) || @info "building the JuliaCall environment failed" stdout = bout stderr = berr
            @test success(bproc)
            success(bproc) || return

            unwind = joinpath(Sys.BINDIR, "..", "lib", "julia", "libunwind.so.8")
            preload = Sys.islinux() && isfile(unwind) ? ("LD_PRELOAD" => unwind,) : ()
            rproc, rout, rerr = _jcb_run(`$rscript --vanilla $_JCB_RSCRIPT $outdir`, renv..., preload...,
                                   "JULIA_HOME" => Sys.BINDIR, "JULIA_PROJECT" => envdir)
            if success(rproc) && _jcb_marker(rout, "SKIP:")
                @test_skip strip(rout)
                return
            end
            rok = _jcb_marker(rout, "OK")
            success(rproc) && rok || @info "R bridge run failed" exitcode = rproc.exitcode termsignal = rproc.termsignal stdout = rout stderr = rerr
            @test success(rproc)
            @test rok
            isfile(joinpath(outdir, "result.txt")) || return

            r = _jcb_kv(joinpath(outdir, "result.txt"))
            Y = permutedims(reduce(hcat, [parse.(Float64, split(l)) for l in eachline(joinpath(outdir, "Y.txt"))]))
            @test size(Y) == (5, 150)
            @info "bridge smoke versions" gllvmTMB = r["info_gllvmTMB"] JuliaCall = r["info_JuliaCall"] julia = r["info_julia"]
            # The embedded Julia loaded THIS checkout, not some other GLLVModels.
            # info_julia is "<VERSION> <pkgversion> <pathof>"; the path may hold spaces.
            @test realpath(split(r["info_julia"], ' '; limit = 3)[3]) == realpath(joinpath(_JCB_REPO, "src", "GLLVModels.jl"))

            nat = GLLVModels.bridge_fit(; y = Y, family = "gaussian", d = 1)
            natS = vec(nat[:loadings] * nat[:loadings]')
            @test nat[:converged]

            # Payload shape and labels survive the transport.
            @test r["fit_class"] == "gllvmTMB_julia,list"
            @test r["fd_class"] == "gllvmTMB_julia,list"
            @test r["fit_model"] == String(nat[:model]) == "gaussian_rr"
            @test r["fit_trait_names"] == join(["t$i" for i in 1:5], ",")
            @test r["fit_n_units"] == "150"
            @test r["fit_converged"] == "1"

            # 1 and 2 against 4: same code on the same numbers. Measured on Totoro with
            # every value written at %.17g: relative difference 0 for logLik, alpha,
            # Lambda Lambda' and sigma_eps. 1e-8 leaves room for BLAS order.
            for pre in ("fit", "fd")
                @test only(_jcb_num(r, "$(pre)_loglik")) ≈ nat[:loglik] rtol = 1e-8
                @test _jcb_num(r, "$(pre)_alpha") ≈ vec(nat[:alpha]) rtol = 1e-8
                @test _jcb_num(r, "$(pre)_S") ≈ natS rtol = 1e-8
                @test only(_jcb_num(r, "$(pre)_sigma_eps")) ≈ nat[:sigma_eps] rtol = 1e-8
            end

            # 3 against 4: two optimisers on one likelihood. Measured on Totoro:
            # |dlogLik| 2.6e-9, alpha 1.3e-14, Lambda Lambda' 3.6e-6, sigma_eps 2.1e-7.
            @test r["tmb_convergence"] == "0"
            @test only(_jcb_num(r, "tmb_loglik")) ≈ nat[:loglik] atol = 1e-6
            @test _jcb_num(r, "tmb_alpha") ≈ vec(nat[:alpha]) atol = 1e-6
            @test maximum(abs, _jcb_num(r, "tmb_S") .- natS) < 1e-4
            @test only(_jcb_num(r, "tmb_sigma_eps")) ≈ nat[:sigma_eps] atol = 1e-5
        end
    end
end
