using Test
using TOML

@testset "P1 R fixture provenance (#1652)" begin
    repo = dirname(dirname(@__DIR__))
    if !isdefined(@__MODULE__, :_p1_fixture_runner)
        include(joinpath(repo, "tools", "p1_fixture_discovery.jl"))
    end
    pin = TOML.parsefile(joinpath(repo, "tools", "core070_oracle_pins.toml"))["P1"]
    version, commit = pin["version"], pin["reference_commit"]
    isrunner(path, source) = _p1_fixture_runner(path, source, version, commit)

    @testset "P1 discovery beyond filenames" begin
        @test isrunner("tools/nested/regenerate.R",
                       "# P1 oracle at $(commit[1:8])\nlibrary(package = \"gllvmTMB\")\n")
        @test isrunner("test/fixtures/regenerate.R",
                       "# gllvm-parity-tag: P1\ngllvmTMB :: gllvmTMB()\n")
        @test isrunner("tools/p1/arbitrarily_named.R", "requireNamespace(\n'gllvmTMB')\n")
        @test isrunner("test/parity/fixtures/regenerate.R",
                       "# gllvmTMB version $version\nrequire(gllvmTMB)\n")
        @test !isrunner("tools/p1/source_only.R", "# library(gllvmTMB)\nreadLines(path)\n")
        @test !isrunner("test/fixtures/other_commit.R",
                        "# gllvmTMB $version at 8010cfd4c\nlibrary(gllvmTMB)\n")
        @test !isrunner("test/fixtures/newer_version.R",
                        "# gllvmTMB version $(version)0\nlibrary(gllvmTMB)\n")
        @test !_p1_calls_guard("# source('p1_gllvmtmb_guard.R')\n# p1_assert_gllvmtmb()\n")
        @test !_p1_calls_guard("source('p1_gllvmtmb_guard.R')\n# p1_assert_gllvmtmb()\n")
        @test _p1_calls_guard("source('p1_gllvmtmb_guard.R')\np1_assert_gllvmtmb ()\n")
        @test _p1_calls_guard("source('tools/core070_source_pin.R')\npin <- core070_source_pin(root, lib, 'P1', sha)\n")

        mktempdir() do root
            for directory in ("test/fixtures", "test/parity/fixtures", "tools/nested")
                mkpath(joinpath(root, directory))
                write(joinpath(root, directory, "regenerate.R"),
                      "# gllvm-parity-tag: P1\nrequireNamespace('gllvmTMB')\n")
            end
            @test sort!(collect(keys(_p1_fixture_sources(root, version, commit)))) == [
                "test/fixtures/regenerate.R",
                "test/parity/fixtures/regenerate.R",
                "tools/nested/regenerate.R",
            ]
        end
    end

    @testset "Repository runners" begin
        sources = _p1_fixture_sources(repo, version, commit)
        # The #825 test checks the exact archived bytes of these four runners.
        archived = Set([
            "test/fixtures/extract_latent_scores_p1/generate_fixture.R",
            "test/fixtures/gen_bridge_readback_p1.R",
            "test/fixtures/gen_mc_simulate_p1.R",
            "tools/phylo_latent/r_reference_p1.R",
        ])
        # D5's receipt verifier binds the historical runner to its run commit.
        # The campaign separately checks source hashes and the installed R functions.
        other_checks = Set([
            "tools/core070_namespace_3_d5_batch.R",
            "tools/true_parity/campaign/run_R.R",
        ])
        @test issubset(union(archived, other_checks), keys(sources))
        for relpath in ("tools/core070_coef_empty_pair_draft.R", "tools/first_seven_behaviour_R.R")
            @test haskey(sources, relpath)
        end
        for (relpath, source) in sort!(collect(sources); by = first)
            relpath in archived && continue
            relpath in other_checks && continue
            @testset "$relpath" begin
                @test _p1_calls_guard(source)
            end
        end
    end

    @testset "The version and commit belong to the same R library" begin
        rscript = Sys.which("Rscript")
        if rscript === nothing
            @test_skip rscript !== nothing
        else
            mktempdir() do tmp
                guard = joinpath(repo, "test", "fixtures", "p1_gllvmtmb_guard.R")
                script = joinpath(tmp, "check_p1_library.R")
                write(script, raw"""
args <- commandArgs(TRUE)
source(args[[1L]])
root <- args[[2L]]

make_install <- function(name, version, commit) {
  lib <- file.path(root, name)
  src <- file.path(root, "pkg")
  dir.create(lib)
  dir.create(src, showWarnings = FALSE)
  dir.create(file.path(src, "R"), showWarnings = FALSE)
  writeLines(c("Package: gllvmTMB", paste("Version:", version),
               "Title: Synthetic Provenance Test Package", "Description: Test package.",
               "Author: Test Runner", "Maintainer: Test Runner <test@example.com>",
               "License: MIT"), file.path(src, "DESCRIPTION"))
  writeLines("export(build_name)", file.path(src, "NAMESPACE"))
  writeLines(sprintf("build_name <- function() '%s'", name), file.path(src, "R", "build.R"))
  ans <- system2(file.path(R.home("bin"), "R"),
                 c("CMD", "INSTALL", "--no-byte-compile", "--no-test-load",
                   "-l", shQuote(lib), shQuote(src)), stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(ans, "status"))) stop(paste(ans, collapse = "\n"))
  pkg <- file.path(lib, "gllvmTMB")
  writeLines(commit, file.path(pkg, "GLLVMTMB_COMMIT"))
  pkg
}

expect_error <- function(expr, message) {
  result <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(result, "error"), grepl(message, conditionMessage(result), fixed = TRUE))
}

pinned <- make_install("pinned", P1_GLLVMTMB_VERSION, P1_GLLVMTMB_COMMIT)
other <- make_install("other", P1_GLLVMTMB_VERSION, strrep("a", 40))
wrong_version <- make_install("wrong-version", "0.7.2", P1_GLLVMTMB_COMMIT)
default_libs <- .libPaths()
.libPaths(c(dirname(other), dirname(pinned), default_libs))
stopifnot(identical(p1_assert_gllvmtmb(pkg_dir = pinned), P1_GLLVMTMB_COMMIT))
expect_error(p1_assert_gllvmtmb(pkg_dir = wrong_version), 'got "0.7.2"')
sidecar <- file.path(dirname(pinned), "sidecar")
dir.create(sidecar)
writeLines(P1_GLLVMTMB_COMMIT, file.path(sidecar, "GLLVMTMB_COMMIT"))
expect_error(p1_assert_gllvmtmb(pkg_dir = sidecar), "gllvmTMB is not installed at")

invisible(loadNamespace("gllvmTMB", lib.loc = dirname(other)))
.libPaths(c(dirname(pinned), dirname(other), default_libs))
stopifnot(identical(gllvmTMB::build_name(), "other"))
expect_error(p1_assert_gllvmtmb(pkg_dir = pinned), "Loaded gllvmTMB is at")
expect_error(p1_assert_gllvmtmb(), "commit mismatch")

unloadNamespace("gllvmTMB")
invisible(loadNamespace("gllvmTMB", lib.loc = dirname(pinned)))
.libPaths(c(dirname(other), dirname(pinned), default_libs))
stopifnot(identical(gllvmTMB::build_name(), "pinned"))
stopifnot(identical(p1_assert_gllvmtmb(), P1_GLLVMTMB_COMMIT))
stopifnot(identical(p1_assert_gllvmtmb(pkg_dir = pinned), P1_GLLVMTMB_COMMIT))
""")
                cmd = `$rscript --vanilla $script $guard $tmp`
                @test withenv("OPENBLAS_NUM_THREADS" => "1") do
                    success(pipeline(cmd; stdout, stderr))
                end
            end
        end
    end
end
