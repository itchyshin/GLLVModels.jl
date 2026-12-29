library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
set.seed(2)
p <- 3L
s <- 16L
n <- 8L
cluster <- sprintf("c%02d", seq_len(s))
unit <- sprintf("u%02d", seq_len(n))
K <- outer(seq_len(s), seq_len(s), function(i,j) .8^abs(i-j))
dimnames(K) <- list(cluster,cluster)
data <- expand.grid(response=factor(c("c","a","b"), levels=c("c","a","b")),
                    cluster=cluster, unit=unit)
phylo <- tcrossprod(c(.8,.55,-.65), drop(t(chol(K)) %*% rnorm(s)))
diagonal <- matrix(rnorm(p*s,sd=.55),p,s)
site <- tcrossprod(c(.4,-.7,.8),rnorm(n))
response_id <- as.integer(data$response)
cluster_index <- cbind(response_id,match(data$cluster,cluster))
unit_index <- cbind(response_id,match(data$unit,unit))
data$value <- phylo[cluster_index] + diagonal[cluster_index] + site[unit_index] +
              rnorm(nrow(data),sd=.3)
formula <- value ~ 0+response+phylo_latent(cluster,d=1,vcv=K)+
           indep(0+response|cluster)+latent(0+response|unit,d=1,unique=FALSE)
controls <- list(formula=formula, data=data, unit="unit", cluster="cluster",
                 control=gllvmTMBcontrol(se=FALSE))
controls[[if (preferred) "response" else "trait"]] <- "response"
fit <- do.call(gllvmTMB,controls)
stopifnot(fit$opt$convergence==0L, isTRUE(fit$use$diag_species), isTRUE(fit$use$rr_B))
a <- diag(suppressMessages(extract_Sigma(fit,level="phy",part="total")$Sigma))
q <- as.numeric(fit$report$sd_q)^2
u <- diag(suppressMessages(extract_Sigma(fit,level="unit",part="total",link_residual="none")$Sigma))
stopifnot(all(q>0),max(u)>0)
options(digits=17)
write.table(data,file.path(out,"crossed-data.tsv"),sep="\t",row.names=FALSE)
write.table(K,file.path(out,"crossed-K.tsv"),sep="\t",row.names=FALSE)
for (link in c("none","auto")) {
  observed <- suppressMessages(extract_phylo_signal(fit,link_residual=link))
  stopifnot(max(abs(observed$H2-a/(a+q)))<1e-12,
            max(abs(observed$V_eta-a-q))<1e-12,
            all(observed$C2_non==0))
  write.table(observed,file.path(out,paste0("crossed-",link,".tsv")),sep="\t",row.names=FALSE)
}
writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,"crossed-loglik.txt"))
