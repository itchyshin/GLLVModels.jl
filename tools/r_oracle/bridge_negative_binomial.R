# Pass output, previous fitted NB fixture directory, Julia project, checkout, Julia bin.
# Add --responses for the local R naming candidate. Pass --kernel and output
# to generate the standalone Gamma and negative-binomial stream fixtures.
args <- commandArgs(TRUE)
if (identical(args[[1L]], "--kernel")) {
  out <- args[[2L]]
  RNGkind("Mersenne-Twister","Inversion","Rejection")
  params <- expand.grid(shape=c(0,.001,.07,.2,.65,.99,1,1.01,2,3.686,3.687,4,8,13.022,13.023,30,100,1e6),
                        scale=c(0,.005,.1,1,5,30,1000))
  params <- params[rep(seq_len(nrow(params)),64L),]
  for (seed in c(-7L,0L,13L,104L,30001L)) {
    set.seed(seed)
    gamma <- rgamma(nrow(params),params$shape,scale=params$scale)
    after <- runif(32)
    writeLines(sprintf("%.17g\t%.17g\t%.17g",params$shape,params$scale,gamma),
               file.path(out,paste0("next-gamma-",seed,".tsv")))
    writeLines(sprintf("%.17g",after),file.path(out,paste0("next-gamma-after-",seed,".txt")))
    set.seed(seed)
    nb <- params[params$shape > 0, ]
    mu <- nb$shape * nb$scale
    count <- rnbinom(nrow(nb),size=nb$shape,mu=mu)
    after <- runif(32)
    writeLines(sprintf("%.17g\t%.17g\t%.17g",nb$shape,mu,count),
               file.path(out,paste0("next-nb-",seed,".tsv")))
    writeLines(sprintf("%.17g",after),file.path(out,paste0("next-nb-after-",seed,".txt")))
  }
  quit(save = "no")
}

library(gllvmTMB)
out <- args[[1L]]
stopifnot(as.character(getRversion()) == "4.5.3")
options(gllvmTMB.julia_project = args[[3L]], gllvmTMB.GLLVModels.jl.path = args[[4L]],
        gllvmTMB.julia_home = args[[5L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
wide <- if ("--responses" %in% args) "responses" else "traits"
formula <- as.formula(sprintf("%s(r1,r2,r3,r4) ~ 1 + latent(1 | unit,d=1,unique=FALSE)", wide))
write_fixture <- function(data, name) {
  write.table(data, file.path(out,paste0(name,".tsv")),sep="\t",
              row.names=FALSE,col.names=FALSE,quote=FALSE)
}
for (family in c("nb1","nb2")) {
  base <- read.delim(file.path(args[[2L]],paste0("next-",family,"-data.tsv")))
  for (variant in c("complete","masked")) {
    tag <- paste(family,variant,sep="-")
    data <- base
    if (variant=="masked") {
      data$r1[3L] <- data$r4[57L] <- NA_integer_
      data[9L,-1L] <- NA_integer_
    }
    y <- t(as.matrix(data[,-1L]))
    dimnames(y) <- list(names(data)[-1L],data$unit)
    mask <- !is.na(y)
    fit <- gllvmTMB(formula, data, unit="unit", engine="julia",
                    family=if (family=="nb1") nbinom1() else nbinom2(),
                    missing=miss_control(response="include"))
    mu <- fitted(fit)
    dispersion <- fit$dispersion_engine
    stopifnot(inherits(fit,"gllvmTMB_julia"), nobs(fit)==sum(mask),
              identical(dimnames(mu),dimnames(y)), all(is.finite(mu)),
              length(dispersion)==nrow(mu), all(dispersion>0),
              length(unique(dispersion))>1L)
    write_fixture(data,paste0(tag,"-input"))
    write_fixture(mu,paste0(tag,"-means"))
    eta <- predict(fit)
    stopifnot(identical(names(eta),c("trait","unit","est")),
              identical(as.character(eta$trait),rep(rownames(mu),ncol(mu))),
              identical(as.character(eta$unit),rep(colnames(mu),each=nrow(mu))),
              max(abs(exp(eta$est)-as.vector(mu))) < 1e-12)
    write_fixture(eta,paste0(tag,"-link-table"))
    writeLines(sprintf("%.17g",dispersion),file.path(out,paste0(tag,"-dispersion.txt")))
    writeLines(sprintf("%.17g",as.numeric(logLik(fit))),file.path(out,paste0(tag,"-loglik.txt")))
    set.seed(19L)
    saved <- .Random.seed
    sim <- simulate(fit,nsim=3L,seed=104L)
    stopifnot(identical(.Random.seed,saved), identical(sim[,1L,drop=FALSE],simulate(fit,seed=104L)),
              identical(as.vector(is.na(sim[,1L])),!as.vector(mask)))
    set.seed(104L)
    ref <- replicate(3L,{
      values <- t(vapply(seq_len(nrow(mu)),function(i) {
        size <- if (family=="nb1") mu[i,]/dispersion[[i]] else dispersion[[i]]
        rnbinom(ncol(mu),mu=mu[i,],size=size)
      },numeric(ncol(mu))))
      values[!mask] <- NA_real_
      as.vector(values)
    })
    stopifnot(identical(unname(sim),ref))
    .Random.seed <- saved
    write_fixture(cbind(rownames(sim),as.data.frame(sim)),paste0(tag,"-sim"))
    for (kind in c("response","pearson")) {
      values <- residuals(fit,type=kind)
      stopifnot(identical(dimnames(values),dimnames(y)),identical(is.na(values),!mask))
      write_fixture(values,paste0(tag,"-resid-",kind))
    }
    for (scale in c("normal","uniform")) {
      ranks <- residuals(fit,type="simulation_rank",nsim=3L,seed=104L,scale=scale)
      stopifnot(identical(.Random.seed,saved),identical(ranks$.row,which(as.vector(mask))))
      only <- residuals(fit,type="simulation_rank",ndraws=3L,seed=104L,scale=scale,trait="r4")
      stopifnot(identical(only$u,ranks$u[ranks$trait=="r4"]))
      write_fixture(ranks[,c(".row","trait","unit","family","observed","u","residual")],
                    paste0(tag,"-ranks-",scale))
    }
    cat(tag,"passed with",sum(mask),"measured cells.\n")
  }
}
