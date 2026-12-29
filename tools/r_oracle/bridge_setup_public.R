suppressPackageStartupMessages(library(gllvmTMB))
paths <- commandArgs(TRUE)
expected <- normalizePath(file.path(paths[1L], "src", "GLLVModels.jl"))
first <- tryCatch(gllvm_julia_setup(jl_path="", julia_home=paths[3L],
                                  julia_project=paths[2L]), error=identity)
stopifnot(inherits(first, "error"), grepl("GLLVMODELS_JL_PATH", conditionMessage(first)))
Sys.setenv(JULIA_PROJECT = "externally-selected-project")
started <- withVisible(gllvm_julia_setup(jl_path=paths[1L], julia_home=paths[3L],
                                         julia_project=paths[2L]))
stopifnot(isTRUE(started$value), !started$visible,
          identical(Sys.getenv("JULIA_PROJECT"), "externally-selected-project"))
loaded <- JuliaCall::julia_eval("pathof(GLLVModels)")
stopifnot(identical(normalizePath(loaded), expected))
again <- withVisible(gllvm_julia_setup(jl_path="", julia_home="unusable",
                                       julia_project="unusable"))
stopifnot(isTRUE(again$value), !again$visible,
          identical(Sys.getenv("JULIA_PROJECT"), "externally-selected-project"))
cat("R setup selected the live GLLVModels project, restored JULIA_PROJECT, and reused the initialized session.\n")
