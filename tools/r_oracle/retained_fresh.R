options(digits = 17)
args <- commandArgs(TRUE)
script <- readLines("tools/r_oracle/retained_getlv.R")
recipe_end <- grep("^write_keyed <-", script)[1] - 1L
eval(parse(text = script[seq_len(recipe_end)]))
write_full <- function(tab, name) {
    formatted <- lapply(tab, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(as.data.frame(formatted, check.names = FALSE), file.path(out, name), row.names = FALSE)
}
capture <- function(args) {
    warnings <- messages <- list()
    result <- tryCatch(withCallingHandlers(do.call(predict, args), warning = function(w) {
        warnings[[length(warnings) + 1L]] <<- w
        invokeRestart("muffleWarning")
    }, message = function(m) {
        messages[[length(messages) + 1L]] <<- m
        invokeRestart("muffleMessage")
    }), error = identity)
    list(result = result, warnings = warnings, messages = messages)
}
flatten <- function(s) gsub("[\n\r]+", " ", s)
check_fit <- function(fit, prefix, layout, raw, outcome, rank) {
    response_key <- fit$trait_col
    fixed_key <- all.vars(delete.response(terms(fit$formula)))[[1L]]
    stopifnot(nzchar(response_key), nzchar(fixed_key), identical(fit$unit_col, "unit"))
    response_values <- as.character(fit$data[[response_key]])
    observed <- fit$tmb_data$is_y_observed == 1L
    unit_values <- as.integer(as.character(fit$data$unit))
    measured <- which(observed)[[1L]]
    masked <- which(!observed & unit_values != 23L)
    has_mask <- length(masked) > 0
    control_row <- if (has_mask) masked[[1L]] else measured
    empty <- if (has_mask) 23L else unit_values[[measured]]
    extra <- 999L
    nd <- data.frame(row_key = paste0("case-", seq_len(6L)),
        est = -(seq_len(6L) + .25),
        unit = c(unit_values[[control_row]], extra, unit_values[[measured]],
                 NA_integer_, empty, unit_values[[control_row]]),
        aux = c("mask", "new", "known", "missing-unit", "empty", "repeat"),
        response = response_values[c(control_row, measured, measured, measured, control_row, control_row)],
        check.names = FALSE)
    names(nd)[[5L]] <- if (layout == "long") fixed_key else response_key
    key <- names(nd)[[5L]]
    nd[[outcome]] <- seq_len(nrow(nd)) + 13L
    unknown <- nd
    unknown[[key]][[3L]] <- "never-seen-response"
    missing_response <- nd
    missing_response[[key]][[3L]] <- NA_character_
    no_unit <- nd[, setdiff(names(nd), "unit"), drop = FALSE]
    both <- nd
    both[[response_key]] <- nd[[key]]
    internal_only <- both[, setdiff(names(both), if (fixed_key != response_key) fixed_key else ""), drop = FALSE]
    no_response <- nd[, setdiff(names(nd), key), drop = FALSE]
    inputs <- list(base = nd, unknown = unknown, missing_response = missing_response,
                   no_unit = no_unit, no_response = no_response, both = both, internal_only = internal_only)
    forms <- list(default = list(), conditional = list(re_form = ~.),
                  conditional_alias = list(re.form = ~.), null = list(re_form = NULL),
                  pop = list(re_form = ~0), pop_alias = list(re.form = ~0),
                  na = list(re_form = NA), numeric_zero = list(re_form = 0),
                  unsupported_formula = list(re_form = ~1),
                  unsupported_string = list(re_form = "population"),
                  duplicate = list(re_form = ~., re.form = ~.))
    scenarios <- rbind(
        data.frame(input = "base", form = names(forms)),
        expand.grid(input = names(inputs)[-1L], form = c("default", "pop"))
    )
    status <- list()
    outputs <- list()
    for (i in seq_len(nrow(scenarios))) {
        input <- scenarios$input[[i]]
        form <- scenarios$form[[i]]
        for (type in c("link", "response")) {
            answer <- capture(c(list(object = fit, newdata = inputs[[input]], type = type), forms[[form]]))
            result <- answer$result
            error <- inherits(result, "error")
            id <- paste(input, form, type, sep = "-")
            status[[id]] <- data.frame(input = input, form = form, type = type,
                error = if (error) class(result)[[1L]] else "",
                message = if (error) flatten(conditionMessage(result)) else "",
                warnings = paste(vapply(answer$warnings, function(w) class(w)[[1L]], ""), collapse = "|"),
                warning_messages = paste(vapply(answer$warnings, function(w) flatten(conditionMessage(w)), ""), collapse = "|"),
                info = paste(vapply(answer$messages, function(m) flatten(conditionMessage(m)), ""), collapse = "|"),
                columns = if (!error) paste(names(result), collapse = "|") else "",
                nrows = if (!error) nrow(result) else 0L)
            if (!error) {
                stopifnot(is.data.frame(result), identical(result$row_key, nd$row_key))
                outputs[[id]] <- data.frame(input = input, form = form, type = type,
                    row_key = result$row_key, unit = if ("unit" %in% names(result)) as.character(result$unit) else NA,
                    response = if (key %in% names(result)) as.character(result[[key]]) else if (response_key %in% names(result)) as.character(result[[response_key]]) else NA,
                    aux = result$aux, est = result$est)
                if (input == "base" && form %in% c("default", "pop")) {
                    write_full(result, paste0(prefix, "-output-", form, "-", type, ".csv"))
                }
            }
        }
    }
    statuses <- do.call(rbind, status)
    results <- do.call(rbind, outputs)
    write_full(nd, paste0(prefix, "-input.csv"))
    write_full(statuses, paste0(prefix, "-status.csv"))
    write_full(results, paste0(prefix, "-predictions.csv"))
    write_full(data.frame(formula = paste(deparse(fit$formula), collapse = ""),
        nobs = nobs(fit), loglik = as.numeric(logLik(fit)), layout = layout,
        status = fit$convergence_status, rank = rank, response_key = response_key, fixed_key = fixed_key,
        unit_key = fit$unit_col), paste0(prefix, "-fit.csv"))
    cat(prefix, "response key", response_key, "fixed key", fixed_key, "success", sum(statuses$error == ""),
        "errors", sum(statuses$error != ""), "warnings", sum(statuses$warnings != ""), "\n")
    for (id in c("base-default-link", "base-pop-link")) {
        pieces <- outputs[[id]]
        cat(id, paste(sprintf("%.10g", pieces$est), collapse = ","), "\n")
    }
    print(unique(statuses[statuses$error != "" | statuses$warnings != "", c("input", "form", "error", "warnings")]), row.names = FALSE)

}
for (layout in c("long", "wide")) {
    for (tag in names(families)) {
        fit <- controlled_fit(tag, layout, "include")$fit
        outcome <- if (layout == "wide") "unneeded_outcome" else if (tag == "poisson") "count" else "value"
        check_fit(fit, paste(tag, layout, "include", sep = "-"), layout, NULL, outcome, 1L)
    }
}
rank_text <- script[grep("data <- read.csv(args[[5L]])", script, fixed = TRUE):
                      (grep("extract_scores(list(fit = rank_two", script, fixed = TRUE) - 1L)]
eval(parse(text = rank_text))
check_fit(rank_two, "nb2-rank-two-long-include", "long", data, "value", 2L)
