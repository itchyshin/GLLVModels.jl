# Generator for the screen parity fixtures (reference: gllvmTMB c6a2bce).
# Usage (from this directory): Rscript gen_parity_screen.R
# Writes <case>_data.csv (unit x trait, NA allowed) and <case>_{traits,pairs,recommendations}.csv
# holding screen_table() output from gllvmTMB::screen_gllvmTMB().
suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(utils::packageVersion("gllvmTMB") >= "0")  # exact commit recorded in PROVENANCE.md
set.seed(20261206)

flip <- function(x, k) { i <- sample(seq_along(x), k); x[i] <- 1 - x[i]; x }

## Case A (n = 60): constant, rare, exact duplicate, exact complement, near-duplicate, plain
n <- 60
base <- rep(c(0, 1), length.out = n)
A <- data.frame(
  all_zero = 0,
  rare = c(1, 1, rep(0, n - 2)),
  base = base,
  base_dup = base,
  base_comp = 1 - base,
  base_near = flip(base, 4),
  plain1 = rbinom(n, 1, 0.5),
  plain2 = rbinom(n, 1, 0.5)
)

## Case B (n = 600): imbalance branches and association branches
n <- 600
x <- rbinom(n, 1, 0.5)
B <- data.frame(
  extreme = sample(rep(c(1, 0), c(10, n - 10))),
  imb = sample(rep(c(1, 0), c(24, n - 24))),
  mid = rbinom(n, 1, 0.4),
  x = x,
  x_strong = flip(x, 10),
  x_assoc = flip(x, 20),
  x_mod = flip(x, 5),
  mid2 = rbinom(n, 1, 0.6)
)

## Case C (n = 120): missing cells, one trait pair with no overlap, one trait with a strong rare tail
n <- 120
y <- rbinom(n, 1, 0.5)
C <- data.frame(
  y1 = y,
  y2 = flip(y, 30),
  y3 = rbinom(n, 1, 0.3),
  only_first = rbinom(n, 1, 0.5),
  only_second = rbinom(n, 1, 0.5)
)
C$y1[sample(n, 10)] <- NA
C$y3[sample(n, 15)] <- NA
C$only_first[61:n] <- NA
C$only_second[1:60] <- NA

## Case D (n = 40): an invalid value (2) in one trait, so pairs are NOT_CHECKED
n <- 40
D <- data.frame(good = rbinom(n, 1, 0.5), bad = rbinom(n, 1, 0.5), other = rbinom(n, 1, 0.5))
D$bad[3] <- 2

cases <- list(A = A, B = B, C = C, D = D)
for (nm in names(cases)) {
  wide <- cases[[nm]]
  utils::write.csv(wide, paste0("case", nm, "_data.csv"), row.names = FALSE, na = "NA")
  df <- cbind(unit = factor(seq_len(nrow(wide))), wide)
  f <- stats::as.formula(sprintf("traits(%s) ~ 1 + latent(1 | unit, d = 2)",
                                 paste(names(wide), collapse = ", ")))
  scr <- suppressWarnings(screen_gllvmTMB(f, data = df, unit = "unit", family = binomial()))
  for (tb in c("traits", "pairs", "recommendations")) {
    utils::write.csv(screen_table(scr, tb), paste0("case", nm, "_", tb, ".csv"),
                     row.names = FALSE, na = "NA")
  }
}
## Case E: non-binomial family -> NOT_CHECKED path, on case A data
fE <- stats::as.formula(sprintf("traits(%s) ~ 1 + latent(1 | unit, d = 2)", paste(names(A), collapse = ", ")))
dfA <- cbind(unit = factor(seq_len(nrow(A))), A)
scrE <- suppressWarnings(screen_gllvmTMB(fE, data = dfA, unit = "unit", family = poisson()))
for (tb in c("traits", "pairs", "recommendations")) {
  utils::write.csv(screen_table(scrE, tb), paste0("caseE_", tb, ".csv"), row.names = FALSE, na = "NA")
}
cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")), "\n")
