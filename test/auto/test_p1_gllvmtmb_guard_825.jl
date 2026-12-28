using SHA
using Test
using TOML

@testset "P1 R fixture generator commit guard (#825)" begin
    repo_root = dirname(dirname(@__DIR__))
    fixtures_dir = joinpath(repo_root, "test", "fixtures")
    pins_file = joinpath(repo_root, "tools", "core070_oracle_pins.toml")
    guard_file = joinpath(fixtures_dir, "p1_gllvmtmb_guard.R")

    pins = TOML.parsefile(pins_file)
    p1 = pins["P1"]
    expected_ver = p1["version"]
    expected_sha = p1["reference_commit"]
    @test expected_sha == "9539352f66f2db2cc26b1c393e67212a359b60c9"

    @test isfile(guard_file)
    guard_src = read(guard_file, String)
    @test occursin("P1_GLLVMTMB_VERSION <- \"$expected_ver\"", guard_src)
    @test occursin("P1_GLLVMTMB_COMMIT <- \"$expected_sha\"", guard_src)
    @test occursin("p1_assert_gllvmtmb <- function(", guard_src)
    @test occursin("packageVersion(\"gllvmTMB\")", guard_src)
    @test occursin("system.file(package = \"gllvmTMB\")", guard_src)
    @test occursin("\"GLLVMTMB_COMMIT\"", guard_src)
    @test occursin("\"GLLVMTMB_P1_COMMIT\"", guard_src)
    @test occursin("invisible(commit)", guard_src)

    ver_esc = replace(expected_ver, "." => "\\.")
    ver_pat = Regex("(?:gllvmTMB|packageVersion|version)[^\\n]{0,80}" * ver_esc, "i")
    load_pat = r"\b(?:library|require|requireNamespace)\s*\(\s*[\"']?gllvmTMB[\"']?\s*[,)]"
    p1_path_pat = r"(?:^|[/._-])p1(?:[/._-]|$)"i
    tools_p1_name_pat = r"_p1(_|\.)"

    function is_p1_generator(rel::AbstractString, src::AbstractString)
        basename(rel) == "p1_gllvmtmb_guard.R" && return false
        loads_gllvmtmb = occursin(load_pat, src) || occursin("gllvmTMB::", src)
        loads_gllvmtmb || return false
        is_p1_path = occursin(p1_path_pat, rel)
        mentions_p1_sha = occursin(expected_sha[1:9], src)
        mentions_p1_tag = occursin(r"gllvm-parity-tag:\s*P1\b", src) ||
            occursin("p1_gllvmtmb_guard.R", src)
        # Version 0.7.1 alone is not enough: historical twin receipts can
        # mention that version while pinning a different commit (for example
        # gen_wtier_crosscov_twin.R pins 8010cfd4c).
        cites_foreign_commit = any(begin
            h = m.match
            !(startswith(expected_sha, h) || startswith(h, expected_sha[1:9]))
        end for m in eachmatch(r"\b[0-9a-f]{9,40}\b", src))
        is_p1_src = mentions_p1_sha || mentions_p1_tag ||
            (occursin(ver_pat, src) && !cites_foreign_commit)
        return is_p1_path || is_p1_src
    end

    function discover_p1_generators(
        dir::AbstractString;
        base_dir::AbstractString = dir,
        basename_pat::Union{Nothing, Regex} = nothing,
    )
        found = String[]
        for (root, _, files) in walkdir(dir)
            for f in files
                endswith(f, ".R") || continue
                basename_pat === nothing || occursin(basename_pat, basename(f)) || continue
                full = joinpath(root, f)
                rel = replace(relpath(full, base_dir), '\\' => '/')
                src = read(full, String)
                if is_p1_generator(rel, src)
                    push!(found, rel)
                end
            end
        end
        sort!(found)
        return found
    end

    function discover_repo_p1_generators(root_dir::AbstractString)
        from_fixtures = discover_p1_generators(
            joinpath(root_dir, "test", "fixtures");
            base_dir = root_dir,
        )
        from_parity = discover_p1_generators(
            joinpath(root_dir, "test", "parity", "fixtures");
            base_dir = root_dir,
        )
        from_tools = discover_p1_generators(
            joinpath(root_dir, "tools");
            base_dir = root_dir,
            basename_pat = tools_p1_name_pat,
        )
        return sort!(vcat(from_fixtures, from_parity, from_tools)),
            sort!(vcat(from_parity, from_tools))
    end

    # Discovery unit check: selects P1 gllvmTMB generators by path or content,
    # excludes the helper itself, non-gllvmTMB scripts, and non-P1 scripts.
    mktempdir() do tmp
        write(joinpath(tmp, "p1_gllvmtmb_guard.R"), "library(gllvmTMB)\n# $expected_sha\n")
        write(joinpath(tmp, "gen_new_p1.R"), "library(gllvmTMB)\n")
        mkdir(joinpath(tmp, "sub"))
        write(joinpath(tmp, "sub", "export_other.R"),
              "# gllvm-parity-tag: P1\nsuppressPackageStartupMessages(library(gllvmTMB))\n")
        write(joinpath(tmp, "plain_helper.R"), "x <- 1 + 1\n")
        write(joinpath(tmp, "gen_p0.R"), "library(gllvmTMB)\n# 0.7.0 b4d5fee6\n")
        write(joinpath(tmp, "gen_other_commit.R"),
              "library(gllvmTMB)\n# Produced with installed gllvmTMB $expected_ver (twin at 8010cfd4c)\n")
        @test discover_p1_generators(tmp) == ["gen_new_p1.R", "sub/export_other.R"]
    end

    mktempdir() do tmp
        mkpath(joinpath(tmp, "test", "fixtures"))
        mkpath(joinpath(tmp, "test", "parity", "fixtures"))
        mkpath(joinpath(tmp, "tools", "sub"))
        write(joinpath(tmp, "test", "fixtures", "p1_gllvmtmb_guard.R"),
              "library(gllvmTMB)\n# $expected_sha\n")
        write(joinpath(tmp, "test", "fixtures", "gen_a_p1.R"), "library(gllvmTMB)\n")
        write(joinpath(tmp, "test", "parity", "fixtures", "gen_b_p1_fixture.R"),
              "requireNamespace(\"gllvmTMB\", quietly = TRUE)\n")
        write(joinpath(tmp, "tools", "group_p1_r.R"), "library(\"gllvmTMB\", lib.loc = lib)\n")
        write(joinpath(tmp, "tools", "sub", "ref_p1.R"), "gllvmTMB::Beta()\n")
        write(joinpath(tmp, "tools", "routes_p1.R"), "# $expected_sha\nx <- 1\n")
        write(joinpath(tmp, "tools", "other_batch.R"), "library(gllvmTMB)\n# $expected_sha\n")
        all_rel, extra_rel = discover_repo_p1_generators(tmp)
        @test extra_rel == [
            "test/parity/fixtures/gen_b_p1_fixture.R",
            "tools/group_p1_r.R",
            "tools/sub/ref_p1.R",
        ]
        @test all_rel == [
            "test/fixtures/gen_a_p1.R",
            "test/parity/fixtures/gen_b_p1_fixture.R",
            "tools/group_p1_r.R",
            "tools/sub/ref_p1.R",
        ]
    end

    # Scripts that stay as they were when their results were recorded: a tracked record stores
    # the script's sha256, so editing the script would break the link from result to script.
    # They keep their own version or commit checks and are exempt from p1_gllvmtmb_guard.R.
    # To guard one of them, regenerate its record first.
    receipts = "docs/dev-log/core070/true-parity-latest/receipts"
    recorded_scripts = Dict(
        "test/fixtures/extract_latent_scores_p1/generate_fixture.R" =>
            "test/fixtures/extract_latent_scores_p1/SHA256SUMS.txt",
        "test/fixtures/gen_bridge_readback_p1.R" =>
            "$receipts/julia-twins/namespace-numeric/bridge_readback.json",
        "test/fixtures/gen_mc_simulate_p1.R" =>
            "$receipts/julia-twins/postfit-twins/simulate_unit_trait.json",
        "tools/core070_family_bridge_p1.R" =>
            "$receipts/family/cases/CORE070-FAMILY-02-LOG-PUBLIC-R-BRIDGE.json",
        "tools/phylo_latent/r_reference_p1.R" =>
            "docs/dev-log/core070/phylo-latent-p1/README.md",
    )
    exceptions = sort!(collect(keys(recorded_scripts)))
    discovered, discovered_extra = discover_repo_p1_generators(repo_root)
    @test issubset(exceptions, discovered)
    @testset "recorded script unchanged: $rel" for rel in exceptions
        script_sha = bytes2hex(sha256(read(joinpath(repo_root, split(rel, '/')...))))
        record = read(joinpath(repo_root, split(recorded_scripts[rel], '/')...), String)
        @test occursin(script_sha, record)
    end
    # The default simulate receipt stores the same fingerprint as the unit-trait one.
    @test occursin(bytes2hex(sha256(read(joinpath(fixtures_dir, "gen_mc_simulate_p1.R")))),
                   read(joinpath(repo_root, split(receipts, '/')..., "julia-twins",
                                 "postfit-twins", "simulate_default.json"), String))

    expected_extra = [
        "test/parity/fixtures/generate_chibar2_p1_fixture.R",
        "tools/core070_c1_behaviour_p1.R",
        "tools/core070_family_bridge_p1.R",
        "tools/core070_grouping_p1_r.R",
        "tools/core070_inference_lambda_reject_p1.R",
        "tools/phylo_latent/r_reference_p1.R",
    ]
    @test Set(discovered_extra) == Set(expected_extra)

    guarded_generators = [rel for rel in discovered if !(rel in exceptions)]
    @test length(guarded_generators) >= 33

    old_guard_line = "stopifnot(as.character(packageVersion(\"gllvmTMB\")) == \"0.7.1\")"

    for rel in guarded_generators
        @testset "$rel" begin
            path = joinpath(repo_root, split(rel, '/')...)
            @test isfile(path)
            src = read(path, String)
            @test occursin("source(", src)
            @test occursin("p1_gllvmtmb_guard.R", src)
            @test occursin("p1_assert_gllvmtmb()", src)
            if startswith(rel, "test/fixtures/")
                @test !occursin(old_guard_line, src)
                @test !occursin("gllvmtmb_commit = \\\"$expected_sha\\\"", src)
                @test !occursin("gllvmtmb_pin = \"$expected_sha\"", src)
                @test !occursin("P1_SHA <- \"$expected_sha\"", src)
                @test !occursin("tstr(\"$expected_sha\")", src)
            end
        end
    end

    remaining_bare = String[]
    for (root, _, files) in walkdir(fixtures_dir)
        for f in files
            endswith(f, ".R") || continue
            full = joinpath(root, f)
            if occursin(old_guard_line, read(full, String))
                push!(remaining_bare, replace(relpath(full, repo_root), '\\' => '/'))
            end
        end
    end
    sort!(remaining_bare)
    @test remaining_bare == [
        "test/fixtures/gen_bridge_readback_p1.R",
        "test/fixtures/gen_mc_simulate_p1.R",
    ]

    rscript = Sys.which("Rscript")
    if rscript !== nothing && success(`$rscript --vanilla -e "1+1"`)
        mktempdir() do tmp
            check_r = joinpath(tmp, "check_p1_guard.R")
            write(check_r, raw"""
args <- commandArgs(trailingOnly = TRUE)
repo_root <- args[[1L]]
guard_file <- args[[2L]]
gen_files <- args[-c(1L, 2L)]

parse(file = guard_file)
for (gf in gen_files) {
  parse(file = file.path(repo_root, gf))
}

source(guard_file)

expect_err <- function(expr, substr_pat) {
  ok <- tryCatch({
    force(expr)
    FALSE
  }, error = function(e) {
    if (!grepl(substr_pat, conditionMessage(e), fixed = TRUE)) {
      stop(sprintf("Expected '%s' in error '%s'", substr_pat, conditionMessage(e)))
    }
    TRUE
  })
  if (!ok) stop(sprintf("Expected error containing '%s', call succeeded", substr_pat))
}

td <- tempfile("p1_guard_pkg_")
dir.create(td, recursive = TRUE)
on.exit(unlink(td, recursive = TRUE), add = TRUE)
marker <- file.path(td, "GLLVMTMB_COMMIT")

Sys.unsetenv("GLLVMTMB_P1_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "GLLVMTMB_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "GLLVMTMB_P1_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "rev-parse HEAD")

Sys.setenv(GLLVMTMB_P1_COMMIT = P1_GLLVMTMB_COMMIT)
r_env <- withVisible(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"))
stopifnot(identical(r_env$value, P1_GLLVMTMB_COMMIT), identical(r_env$visible, FALSE))

Sys.setenv(GLLVMTMB_P1_COMMIT = "0000000000000000000000000000000000000000")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "commit mismatch")

writeLines(paste0("  ", P1_GLLVMTMB_COMMIT, "  "), marker)
r_m <- withVisible(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"))
stopifnot(identical(r_m$value, P1_GLLVMTMB_COMMIT), identical(r_m$visible, FALSE))

Sys.setenv(GLLVMTMB_P1_COMMIT = P1_GLLVMTMB_COMMIT)
writeLines("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "commit mismatch")

writeLines(c(P1_GLLVMTMB_COMMIT, P1_GLLVMTMB_COMMIT), marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "non-empty lines")

writeLines(P1_GLLVMTMB_COMMIT, marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.0"), "packageVersion")
expect_err(p1_assert_gllvmtmb(pkg_dir = "", installed_version = "0.7.1"), "not installed")
""")
            cmd = `$rscript --vanilla $check_r $repo_root $guard_file $guarded_generators`
            @test (run(cmd); true)
        end
    end
end
