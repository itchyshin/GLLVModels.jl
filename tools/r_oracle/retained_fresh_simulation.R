options(digits=17)
script <- readLines("tools/r_oracle/retained_getlv.R")
eval(parse(text = script[seq_len(grep("^write_keyed <-", script)[1] - 1L)]))
seed <- 4371L
for (tag in c("poisson", "grouped-binomial")) {
  for (layout in c("wide", "long")) {
    fit <- controlled_fit(tag, layout, "include")$fit
    nd <- data.frame(row=1:4, unit=c(2L,999L,NA_integer_,2L),
                     response=c("a","b","c","a"), weights=c(2L,9L,1L,13L))
    if (layout == "wide") names(nd)[names(nd)=="response"] <- "trait"
    new <- suppressMessages(simulate(fit, newdata=nd, nsim=2L, seed=seed))
    same <- suppressMessages(simulate(fit, newdata=nd, nsim=2L, seed=seed, condition_on_RE=TRUE))
    stopifnot(identical(new,same), identical(dim(new),c(4L,2L)))
    eta <- suppressMessages(predict(fit, newdata=nd, type="link")$est)
    set.seed(seed)
    replay <- replicate(2L, vapply(seq_len(nrow(nd)), function(i) {
      if (tag == "poisson") rpois(1L, exp(eta[i])) else rbinom(1L,nd$weights[i],plogis(eta[i]))
    },numeric(1L)))
    stopifnot(identical(unname(new),replay))
    one <- nd[1L,,drop=FALSE]
    singleton <- suppressMessages(simulate(fit, newdata=one, nsim=2L, seed=seed))
    stopifnot(is.matrix(singleton), identical(dim(singleton),c(2L,1L)))
    default <- suppressMessages(simulate(fit, newdata=one, seed=seed))
    stopifnot(identical(dim(default),c(1L,1L)))
    names(nd)[names(nd)=="trait"] <- "response"
    write.csv(data.frame(nd,eta=eta,sim1=new[,1L],sim2=new[,2L]),
              file.path(out,paste0(tag,"-",layout,".csv")),row.names=FALSE)
    write.csv(data.frame(singleton=singleton[,1L]),
              file.path(out,paste0(tag,"-",layout,"-singleton.csv")),row.names=FALSE)
  }
}
