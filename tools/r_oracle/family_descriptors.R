library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
options(digits = 17, lifecycle_verbosity = "warning")
names_plain <- c("gamma_mix", "lognormal_mix", "nbinom2_mix", "truncated_nbinom1")
names_delta <- c("delta_beta", "delta_gamma_mix", "delta_gengamma", "delta_lognormal_mix",
                 "delta_truncated_nbinom1", "delta_truncated_nbinom2")
mix <- c(names_plain[1:3], "delta_gamma_mix", "delta_lognormal_mix")
typed <- c("delta_gengamma", "delta_lognormal_mix")
links <- c("log", "identity", "inverse", "logit", "probit", "cloglog", "cauchit", "sqrt", "1/mu^2",
           "bad", "NULL")
rename <- "--responses" %in% args
helper <- if (rename) "responses" else "traits"
label <- if (rename) "response" else "trait"

fit_status <- function(f) {
  w <- data.frame(unit=seq_len(20), a=2 + seq_len(20) %% 6, b=1 + seq_len(20) %% 5)
  if (identical(f$family,c("binomial","Beta"))) { w$a <- w$a / 10; w$b <- w$b / 10 }
  if (isTRUE(f$delta)) w$a[c(3,15)] <- 0
  long <- data.frame(unit=rep(w$unit,2),value=c(w$a,w$b))
  long[[label]] <- factor(rep(c("a","b"),each=nrow(w)),levels=c("a","b"))
  wide_args <- list(as.formula(sprintf("%s(a,b) ~ 1",helper)), w, unit="unit", family=f,
                    control=gllvmTMBcontrol(se=FALSE), silent=TRUE)
  long_args <- list(as.formula(sprintf("value ~ 0 + %s",label)), long, unit="unit", family=f,
                    control=gllvmTMBcontrol(se=FALSE), silent=TRUE)
  long_args[[label]] <- label
  classify <- function(call) {
    fitted <- tryCatch(suppressWarnings(suppressMessages(do.call(gllvmTMB,call))),error=identity)
    if (!inherits(fitted,"error")) return("admitted")
    message <- conditionMessage(fitted)
    if (grepl("only the standard",message,fixed=TRUE)) return("delta_type")
    if (grepl("Unsupported delta family",message,fixed=TRUE)) return("delta_family")
    if (grepl("Unsupported family",message,fixed=TRUE)) return("family")
    stop(message)
  }
  c(wide=classify(wide_args),long=classify(long_args))
}

decode <- function(value) {
  switch(value, "NULL"=NULL, "TRUE"=TRUE, "NaN"=NaN, "Inf"=Inf, "vector"=c(0.2,0.4), value)
}
describe <- function(f) {
  component_names <- if (isTRUE(f$delta)) c(f[[1L]]$family,f[[2L]]$family) else f$family
  transform <- function(component) {
    forward <- component$linkfun(0.4)
    inverse <- if (component$family %in% c("truncated_nbinom1","truncated_nbinom2"))
      component$linkinv(0.3,phi=0.8) else component$linkinv(0.3)
    c(forward,inverse)
  }
  values <- if (isTRUE(f$delta)) c(transform(f[[1L]]),transform(f[[2L]])) else c(transform(f),NA_real_,NA_real_)
  c(family=paste(f$family,collapse="|"), link=paste(f$link,collapse="|"),
    components=paste(component_names,collapse="|"),
    mode=if (is.null(f$type)) "-" else f$type,
    probability=if (!"p_extreme" %in% names(f)) "-" else if (is.null(f$p_extreme)) "NULL" else as.character(f$p_extreme),
    clean=if (is.null(f$clean_name)) "-" else f$clean_name,
    forward1=values[1L], inverse1=values[2L], forward2=values[3L], inverse2=values[4L])
}

records <- list()
check <- function(name, arg="-", value="-", fit=FALSE) {
  ctor <- getExportedValue("gllvmTMB",name)
  options <- if (arg == "-") list() else {
    decoded <- decode(value)
    if (arg == "p_extreme" && value %in% c("0.23","-0.1","0","1")) decoded <- as.numeric(value)
    setNames(list(decoded),arg)
  }
  ref <- tryCatch(do.call(ctor,options),error=identity)
  row <- c(name=name, argument=arg, input=value)
  if (inherits(ref,"error")) {
    tail <- c(accepted="false", family="-", link="-", components="-",mode="-", probability="-",
              clean="-",forward1=NA,inverse1=NA,forward2=NA,inverse2=NA,wide="-",long="-")
  } else {
    tail <- c(accepted="true",describe(ref), if (fit) fit_status(ref) else c(wide="-",long="-"))
  }
  records[[length(records)+1L]] <<- c(row,tail)
}

for (name in c(names_plain,names_delta)) check(name,fit=TRUE)
for (name in names_plain) for (link in links) check(name,"link",link)
for (name in names_delta) {
  for (which in c("link1","link2")) for (link in links) check(name,which,link)
}
for (name in mix) for (prob in c("NULL","0.23","-0.1","0","1","TRUE","NaN","Inf","vector","bad"))
  check(name,"p_extreme",prob)
for (name in typed) for (type in c("standard","poisson-link","s","p","NULL","invalid"))
  check(name,"type",type,fit=type %in% c("standard","poisson-link"))
write.table(do.call(rbind,records),file.path(out,"constructors.tsv"),sep="\t",row.names=FALSE,quote=FALSE)

aliases <- lapply(c("gamma","lognormal"),function(amount) {
  legacy <- paste0("delta_poisson_link_",amount)
  ordinary <- paste0("delta_",amount)
  ctor <- getExportedValue("gllvmTMB",legacy)
  warnings <- character()
  old <- withCallingHandlers(ctor(),warning=function(w) {
    warnings <<- c(warnings,conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  now <- getExportedValue("gllvmTMB",ordinary)(link1="logit",link2="log",type="poisson-link")
  stopifnot(length(warnings)==1L, grepl("deprecated",warnings[[1L]],fixed=TRUE),
            identical(describe(old),describe(now)), identical(fit_status(old),fit_status(now)),
            inherits(try(ctor(link1="logit"),silent=TRUE),"try-error"))
  c(legacy=legacy, ordinary=ordinary, link1=now$link[1L], link2=now$link[2L],
    mode=now$type, fit_status(now))
})
write.table(do.call(rbind,aliases),file.path(out,"aliases.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
