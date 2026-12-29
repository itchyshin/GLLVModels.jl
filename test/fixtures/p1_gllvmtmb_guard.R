## Shared provenance guard for P1 R fixture generators (#825).
## Asserts that gllvmTMB is installed at packageVersion 0.7.1 and at the exact
## P1 git commit (tools/core070_oracle_pins.toml [P1]).

P1_GLLVMTMB_VERSION <- "0.7.1"
P1_GLLVMTMB_COMMIT <- "9539352f66f2db2cc26b1c393e67212a359b60c9"

p1_assert_gllvmtmb <- function(
  expected_commit = P1_GLLVMTMB_COMMIT,
  expected_version = P1_GLLVMTMB_VERSION,
  pkg_dir = system.file(package = "gllvmTMB"),
  installed_version = NULL
) {
  if (!nzchar(pkg_dir)) {
    stop("gllvmTMB is not installed on .libPaths().", call. = FALSE)
  }
  loaded <- "gllvmTMB" %in% loadedNamespaces()
  if (loaded) {
    loaded_dir <- getNamespaceInfo(asNamespace("gllvmTMB"), "path")
    if (!identical(normalizePath(pkg_dir), normalizePath(loaded_dir))) {
      stop(
        sprintf(
          paste0("Loaded gllvmTMB is at %s, but the guard was given %s.\n",
                 "> Start a fresh R session with the pinned library first on .libPaths()."),
          loaded_dir, pkg_dir
        ),
        call. = FALSE
      )
    }
  }
  ver <- if (loaded) {
    getNamespaceVersion("gllvmTMB")
  } else if (is.null(installed_version)) {
    installed_dir <- find.package("gllvmTMB", lib.loc = dirname(pkg_dir), quiet = TRUE)
    if (length(installed_dir) != 1L ||
        !identical(normalizePath(pkg_dir), normalizePath(installed_dir))) {
      stop(
        sprintf("gllvmTMB is not installed at %s.\n> Pass the path to the installed gllvmTMB package.", pkg_dir),
        call. = FALSE
      )
    }
    utils::packageVersion("gllvmTMB", lib.loc = dirname(pkg_dir))
  } else {
    installed_version
  }
  ver <- as.character(ver)
  if (!identical(ver, expected_version)) {
    stop(
      sprintf(
        "Expected gllvmTMB packageVersion == \"%s\", got \"%s\" (at %s).",
        expected_version, ver, pkg_dir
      ),
      call. = FALSE
    )
  }
  marker_file <- file.path(pkg_dir, "GLLVMTMB_COMMIT")
  if (file.exists(marker_file)) {
    lines <- trimws(readLines(marker_file, warn = FALSE))
    lines <- lines[nzchar(lines)]
    if (length(lines) != 1L) {
      stop(
        sprintf(
          "Expected a single commit SHA in \"%s\", found %d non-empty lines.",
          marker_file, length(lines)
        ),
        call. = FALSE
      )
    }
    commit <- lines[[1L]]
    commit_source <- marker_file
  } else {
    commit <- trimws(Sys.getenv("GLLVMTMB_P1_COMMIT", unset = ""))
    if (!nzchar(commit)) {
      stop(
        paste0(
          "gllvmTMB commit provenance is missing: neither marker file \"",
          marker_file,
          "\" nor environment variable GLLVMTMB_P1_COMMIT is set.\n",
          "Record the commit in the installed library before running P1 generators:\n",
          "  git -C /path/to/gllvmTMB rev-parse HEAD > \"", marker_file, "\"\n",
          "or set GLLVMTMB_P1_COMMIT=", expected_commit, "."
        ),
        call. = FALSE
      )
    }
    commit_source <- "env GLLVMTMB_P1_COMMIT"
  }
  if (!identical(commit, expected_commit)) {
    stop(
      sprintf(
        "gllvmTMB commit mismatch (%s): expected P1 commit \"%s\", got \"%s\".",
        commit_source, expected_commit, commit
      ),
      call. = FALSE
    )
  }
  invisible(commit)
}
