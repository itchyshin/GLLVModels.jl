library(gllvmTMB)
out <- commandArgs(TRUE)[[1L]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

make_kernel <- function(pair12, pair13, pair23) {
  matrix(c(1, pair12, pair13, pair12, 1, pair23, pair13, pair23, 1), 3, 3)
}
a <- make_kernel(.3, 0, 0)
b <- make_kernel(.15, .15 * sqrt(3), 0)
c <- make_kernel(.24, .18, 0)
d <- diag(3)
e <- 2 * d
dimnames(a) <- dimnames(b) <- dimnames(c) <- dimnames(d) <- dimnames(e) <-
  list(c("u3", "u1", "u2"), c("u3", "u1", "u2"))
b <- b[c(2,3,1), c(2,3,1)]
result <- diagnose_kernel_separability(phy = a, spatial = b, network = c, identity = d, diagonal = e)
stopifnot(result$similarity["identity","diagonal"] == 1, result$similarity["phy","identity"] == 0)
write.table(result$pairs, file.path(out,"pairs.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
write.table(result$similarity, file.path(out,"similarity.tsv"), sep="\t", row.names=FALSE, col.names=FALSE)
writeLines(result$note, file.path(out,"note.txt"))
raw <- unname(result$similarity["phy","spatial"])
boundary <- diagnose_kernel_separability(a, b, thresholds=c(near_orthogonal=raw, high=.8))
stopifnot(boundary$pairs$overlap_class == "moderate",
          identical(boundary$pairs[1:2], data.frame(level_1="K1",level_2="K2")))
for (expr in list(quote(diagnose_kernel_separability(a)), quote(diagnose_kernel_separability(a, unname(b))),
                  quote(diagnose_kernel_separability(a, b, thresholds=c(near_orthogonal=.8, high=.5))))) {
  stopifnot(inherits(tryCatch(eval(expr),error=identity),"error"))
}
cat("Kernel separability alignment, naming, threshold boundaries and refusals passed.\n")
