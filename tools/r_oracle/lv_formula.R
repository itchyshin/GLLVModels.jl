# Rscript --vanilla lv_formula.R fixture.csv output-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[2L], recursive = TRUE, showWarnings = FALSE)
save_table <- function(x, name) {
  write.table(x, file.path(args[2L], paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE, na = "NA")
}
wide <- read.csv(args[1L])
wide$group <- rep(c("early", "late", "late", "early"), length.out = nrow(wide))
r <- c("a", "b", "c")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
long <- data.frame(unit = rep(wide$unit, 3L), label = rep(r, each = nrow(wide)),
                   x = rep(wide$x, 3L), group = rep(wide$group, 3L),
                   value = unlist(wide[r], use.names = FALSE))
names(long)[2L] <- label

for (scenario in c("numeric", "factor", "reordered")) {
  lv <- if (scenario == "factor") "x + group" else "x"
  names <- if (scenario == "reordered") "c,a,b" else "a,b,c"
  wf <- as.formula(sprintf("%s(%s) ~ 1 + latent(1|unit,d=1,unique=FALSE,lv=~%s)", helper, names, lv))
  lf <- as.formula(sprintf("value ~ 0 + %s + latent(0+%s|unit,d=1,unique=FALSE,lv=~%s)",
                           label, label, lv))
  for (layout in if (scenario == "reordered") "wide" else c("wide", "long")) {
    spec <- list(if (layout == "wide") wf else lf, if (layout == "wide") wide else long,
                 unit = "unit", silent = TRUE, control = gllvmTMBcontrol(n_init = 1L, init_jitter = 0))
    if (layout == "long") spec[[label]] <- label
    fit <- do.call(gllvmTMB, spec)
    stopifnot(fit$opt$convergence == 0L)
    tag <- paste(scenario, layout, sep = "-")
    save <- function(data, name) save_table(data, paste(tag, name, sep = "-"))
    save(data.frame(loglik = as.numeric(logLik(fit)), count = nobs(fit)), "fit")
    save(extract_lv_effects(fit), "axis")
    save(extract_lv_effects(fit, type = "trait_effect", conf.level = .90), "response")
    for (component in c("total", "mean", "innovation")) {
      scores <- extract_ordination(fit, component = component)$scores
      save(data.frame(unit = rownames(scores), scores), component)
    }
    for (mode in c("conditional", "intercept")) {
      control <- if (mode == "conditional") NULL else ~0
      tab <- predict(fit, re_form = control)
      save(data.frame(unit = tab$unit, response = tab[[fit$trait_col]], est = tab$est), mode)
    }
    if (layout == "long" && scenario == "numeric") {
      grid <- long[c(1L, 61L, 121L, 2L, 62L, 122L), , drop = FALSE]
      grid$unit[4:6] <- "new_unit"
      grid$x <- grid$x + 3
      tab <- suppressMessages(predict(fit, newdata = grid))
      save(data.frame(unit = tab$unit, response = tab[[fit$trait_col]], est = tab$est), "fresh")
      spec$control <- gllvmTMBcontrol(n_init = 1L, init_jitter = 0, se = FALSE)
      skipped <- extract_lv_effects(do.call(gllvmTMB, spec))
      stopifnot(all(is.na(skipped$std.error)), all(is.na(skipped$lower)), all(is.na(skipped$upper)))
      save(skipped, "skipped")
    }
  }
}
