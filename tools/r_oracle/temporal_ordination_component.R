library(gllvmTMB)
fixture <- expand.grid(series = paste0("s", 1:3), occasion = c(1L, 3L, 7L),
                       trait = paste0("t", 1:3), KEEP.OUT.ATTRS = FALSE,
                       stringsAsFactors = FALSE)
fixture$value <- with(fixture, as.numeric(factor(trait)) + occasion/10)
fixture$within_unit <- with(fixture, paste(series, occasion))
control <- gllvmTMBcontrol(n_init = 1L, se = FALSE)
fit <- function(form) suppressWarnings(gllvmTMB(form, data = fixture, unit = "series",
  unit_obs = "within_unit", family = gaussian(), control = control, silent = TRUE))
state <- fit(value ~ 0 + trait + temporal_latent(0 + trait | series, time = occasion))
for (level in c("unit", "B")) {
  default <- extract_ordination(state, level = level)
  stopifnot(identical(default, extract_ordination(state, level = level, component = "total")),
            length(default$row_id) == 9L, all(is.finite(default$scores)))
  for (component in c("innovation", "mean")) {
    err <- tryCatch(extract_ordination(state, level = level, component = component), error = identity)
    stopifnot(inherits(err, "gllvmTMB_ordination_temporal_component_unsupported"))
  }
}
for (component in c("total", "innovation", "mean")) {
  stopifnot(is.null(extract_ordination(state, level = "W", component = component)))
}
ordinary <- fit(value ~ 0 + trait + temporal_indep(0 + trait | series, time = occasion) +
    latent(0 + trait | series, d = 1, unique = FALSE) +
    latent(0 + trait | within_unit, d = 1, unique = FALSE))
for (level in c("unit", "unit_obs")) {
  default <- extract_ordination(ordinary, level = level)
  stopifnot(!is.null(default),
    identical(default, extract_ordination(ordinary, level = level, component = "total")),
    identical(default, extract_ordination(ordinary, level = level, component = "innovation")),
    all(extract_ordination(ordinary, level = level, component = "mean")$scores == 0))
}
for (group in c("series", "within_unit")) {
  level <- if (group == "series") "unit" else "unit_obs"
  for (mode in c("indep", "dep", "latent")) {
    bar <- call("|", quote(0 + trait), as.name(group))
    term <- if (mode == "latent") call(mode, bar, d = 1L) else call(mode, bar)
    f <- fit(as.formula(call("~", quote(value), call("+",
      quote(0 + trait + temporal_indep(0 + trait | series, time = occasion)), term))))
    default <- extract_ordination(f, level = level)
    stopifnot(identical(default, extract_ordination(f, level = level, component = "total")),
      identical(default, extract_ordination(f, level = level, component = "innovation")))
    means <- extract_ordination(f, level = level, component = "mean")
    if (mode == "indep") stopifnot(is.null(default), is.null(means))
    else stopifnot(!is.null(default), identical(dim(means$scores), dim(default$scores)),
      all(means$scores == 0), identical(means$row_id, default$row_id))
  }
}
cat("Pinned R: explicit total = omitted, temporal states reject mean and innovation, absent W returns NULL, both composed ordinary tiers accept all three.\n")
cat("gllvmTMB", format(packageVersion("gllvmTMB")), find.package("gllvmTMB"), "\n")
