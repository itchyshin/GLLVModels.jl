# Static inventory for the pinned R fixture check. It finds existing naming
# conventions and explicit pin declarations without executing any R script.
function _p1_fixture_runner(path::AbstractString, source::AbstractString, version, commit)
    basename(path) == "p1_gllvmtmb_guard.R" && return false
    code = _p1_r_code(source)
    loads_package = occursin(
        r"""\b(?:library|require|requireNamespace)\s*\(\s*(?:package\s*=\s*)?['"]?gllvmTMB['"]?\s*[,)]|\bgllvmTMB\s*::""",
        code,
    )
    loads_package || return false

    occursin(r"(?:^|[/._-])p1(?:[/._-]|$)"i, path) && return true
    occursin(r"gllvm-parity-tag:\s*P1\b|p1_gllvmtmb_guard\.R|\bfrozen P1 (?:oracle|R library)\b", source) &&
        return true
    commits = [m.match for m in eachmatch(r"\b[0-9a-f]{8,40}\b", source)]
    any(sha -> startswith(commit, sha), commits) && return true

    # A patch version alone cannot override another commit, even if both
    # historical builds reported that same version.
    version_pattern = Regex("(?:gllvmTMB|packageVersion|version)[^\\n]{0,80}\\b" *
                            replace(version, "." => "\\.") * "\\b(?!\\.\\d)", "i")
    return isempty(commits) && occursin(version_pattern, source)
end

_p1_r_code(source) = replace(source, r"(?m)^[ \t]*#.*$" => "")

function _p1_fixture_sources(root, version, commit)
    runners = Dict{String,String}()
    for directory in ("test/fixtures", "test/parity/fixtures", "tools")
        for (dir, _, files) in walkdir(joinpath(root, directory))
            for name in files
                endswith(name, ".R") || continue
                path = joinpath(dir, name)
                rel = replace(relpath(path, root), '\\' => '/')
                source = read(path, String)
                _p1_fixture_runner(rel, source, version, commit) && (runners[rel] = source)
            end
        end
    end
    return runners
end

function _p1_calls_guard(source)
    code = _p1_r_code(source)
    fixture_guard = occursin("p1_gllvmtmb_guard.R", code) &&
                    occursin(r"\bp1_assert_gllvmtmb\s*\(", code)
    batch_guard = occursin("core070_source_pin.R", code) &&
                  occursin(r"\bcore070_source_pin\s*\(", code)
    return occursin(r"\bsource\s*\(", code) && (fixture_guard || batch_guard)
end
