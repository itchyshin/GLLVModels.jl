# Run with the pinned R library selected by R_LIBS_USER.
options(digits = 17)
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
candidate <- "responses" %in% getNamespaceExports("gllvmTMB")
wide <- read.csv(args[[1]])
wide$x <- (wide$id - mean(wide$id)) / 10
wide$habitat <- factor(ifelse(wide$id %% 2L, "core", "edge"), levels = c("edge", "core"))
labels <- c("a", "b", "c")
data <- do.call(rbind, lapply(labels, function(response) {
    data.frame(id = wide$id, trait = factor(response, levels = labels), value = wide[[response]],
               x = wide$x, habitat = wide$habitat)
}))
newdata <- data.frame(id = c(4L, 997L, 7L, 4L, 997L, 4L), trait = c("b", "a", "c", "b", "a", "b"),
                      x = c(0.1, 0.2, -0.3, 0.1, 0.2, -1.7), habitat = "core")
for (layout in c("long", "wide")) {
    if (layout == "long" && candidate) {
        long_data <- data
        names(long_data)[2L] <- "response"
        fit <- gllvmTMB(value ~ 0 + response + x + habitat + latent(0 + response | id, d = 1, unique = FALSE),
            long_data, response = "response", unit = "id")
    } else if (layout == "long") {
        fit <- gllvmTMB(value ~ 0 + trait + x + habitat + latent(0 + trait | id, d = 1, unique = FALSE),
            data, trait = "trait", unit = "id")
    } else if (candidate) {
        fit <- gllvmTMB(responses(a,b,c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
            wide, unit = "id")
    } else {
        fit <- gllvmTMB(traits(a,b,c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
            wide, unit = "id")
    }
    fresh_rows <- newdata
    names(fresh_rows)[2L] <- fit$trait_col
    stopifnot(fit$convergence_status == "converged")
    train <- predict(fit, type = "response")
    train_fixed <- predict(fit, type = "response", re_form = ~0)
    fitted_mode <- train$est - train_fixed$est
    at <- match(paste(newdata$id, newdata$trait), paste(train$id, train[[fit$trait_col]]))
    fresh <- predict(fit, newdata = fresh_rows, type = "response")
    fixed <- predict(fit, newdata = fresh_rows, type = "response", re_form = ~0)
    noid <- predict(fit, newdata = subset(fresh_rows, select = -id), type = "response", re_form = ~0)
    stopifnot(nrow(fresh) == nrow(newdata), identical(fresh$est[c(1, 2)], fresh$est[c(4, 5)]),
              max(abs(fresh$est - fixed$est - ifelse(is.na(at), 0, fitted_mode[at]))) < 1e-12,
              identical(fixed$est, noid$est),
              inherits(tryCatch(predict(fit, newdata = subset(fresh_rows, select = -id)), error = identity), "error"))
    stopifnot(identical(as.character(fresh[[fit$trait_col]]), as.character(fresh_rows[[fit$trait_col]])),
              identical(as.character(fresh$id), as.character(newdata$id)))
    missing_response <- fresh_rows
    missing_response[[fit$trait_col]] <- NULL
    stopifnot(inherits(tryCatch(predict(fit, newdata = missing_response), error = identity), "error"))
    unknown <- fresh_rows
    unknown$habitat[1] <- "bog"
    rejected <- tryCatch(predict(fit, newdata = unknown), error = identity)
    if (layout == "long") stopifnot(inherits(rejected, "error"))
    write.table(data.frame(newdata, conditional = fresh$est, population = fixed$est),
                file.path(args[[2]], paste0(layout, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
    cat(layout, "passed with", fit$trait_col, "as the response key\n")
}
