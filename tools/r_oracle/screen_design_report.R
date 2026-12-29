# Paired screen report on the explicit intercept and duplicated predictors.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 1L) stop("Usage: screen_design_report.R OUTPUT_DIR")
dir.create(args[[1]], recursive = TRUE, showWarnings = FALSE)
table_out <- function(table, name) {
  write.table(table, file.path(args[[1]], paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, quote = FALSE, na = "NA")
}

controls <- list(
  default = screen_control(),
  explicit = screen_control(rare_warn_n = 9.8, discordant_strong_n = 0.9,
                            prevalence_warn = c(0, 1), phi_warn = 0, phi_strong = 1)
)
for (name in names(controls)) {
  control <- controls[[name]]
  writeLines(vapply(names(control), function(key)
    paste(key, paste(control[[key]], collapse = ","), sep = "\t"), ""),
    file.path(args[[1]], paste0(name, "-control.tsv")))
}

x <- rep(c(0L, 1L), 6L)
data <- data.frame(unit = factor(seq_along(x)), a = x, b = 1L - x, x = x, x_dup = x)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
formula <- as.formula(paste0(helper, "(a, b) ~ 1 + x + x_dup + latent(1 | unit, d = 2)"))
screen <- screen_gllvmTMB(formula, data, unit = "unit", family = binomial())
stopifnot(identical(screen_table(screen), screen_table(screen, "summary")))
for (name in c("summary", "design", "traits", "pairs", "recommendations")) {
  table_out(screen_table(screen, name), name)
}

label <- if (helper == "responses") "response" else "trait"
tables <- c("summary", "traits", "pairs", "response_dependencies", "units",
            "design", "separation", "recommendations", "settings")
run <- function(tag, formula, data, family = binomial(), weights = NULL, unit = "unit") {
  arguments <- list(as.formula(formula), data = data, family = family, unit = unit, weights = weights)
  arguments$trait <- label
  result <- do.call(screen_gllvmTMB, arguments)
  for (table in tables) table_out(screen_table(result, table), paste(tag, table, sep = "-"))
}
wide <- data.frame(unit = seq_len(16), a = rep(c(0L,1L,0L,1L), 4),
                   b = rep(c(0L,0L,1L,1L), 4), x = rep(1:4, each = 4))
wide$w <- rep(c(1L, 2L, 1L, 3L), 4)
wide$f_a <- 3L - wide$a
wide$f_b <- 4L - wide$b
long <- rbind(data.frame(unit=wide$unit, value=wide$a, x=wide$x, failures=wide$f_a, w=wide$w),
              data.frame(unit=wide$unit, value=wide$b, x=wide$x, failures=wide$f_b, w=wide$w))
long[[label]] <- rep(c("a", "b"), each = nrow(wide))
long <- long[rev(seq_len(nrow(long))), ]
base <- paste0(helper, "(a,b) ~ 1 + x + latent(1 | unit, d=1, unique=FALSE)")
long_rhs <- sprintf("0 + %s + %s:x + latent(0 + %s | unit, d=1, unique=FALSE)",
                    label, label, label)
run("wide", base, wide, family=binomial("probit"), unit=NULL)
run("long", paste("value ~", long_rhs), long)
run("wide-weight", base, wide, weights=wide$w)
run("long-weight", paste("value ~", long_rhs), long, weights=long$w)
run("wide-pair", paste0(helper, "(a=cbind(a,f_a), b=cbind(b,f_b)) ~ 1 + x"), wide)
run("long-pair", paste("cbind(value,failures) ~", long_rhs), long)
wide$a[c(2,5)] <- NA
long$value[c(4,11)] <- NA
run("wide-masked", base, wide)
run("long-masked", paste("value ~", long_rhs), long)
run("unitless", paste0(helper, "(a,b) ~ 1"), wide[c("a","b")], unit=NULL)

auto_formula <- as.formula(paste0(helper, "(a,b) ~ 1 + latent(1 | unit, d=\"auto\", unique=FALSE)"))
stopifnot(inherits(tryCatch(screen_gllvmTMB(auto_formula, wide, family=binomial()), error=identity), "error"))

wide$a <- rep(c(0L,1L,0L,1L),4)
long$value <- rev(c(wide$a, wide$b))
wide$habitat <- factor(rep(c("open","forest","urban","forest"),4))
run("factor", paste0(helper,"(a,b) ~ 1 + habitat"), wide)
run("reversed", paste0(helper,"(b,a) ~ 1 + latent(1 | unit, d=1.0, unique=FALSE)"), wide)
run("common", "value ~ 1 + x", long)
run("poisson", paste0(helper,"(a,b) ~ 1"), wide, family=poisson())
