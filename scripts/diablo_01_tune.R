# =====================================================================
# DIABLO (mixOmics block.splsda) — ACC vs NFA
# Step 1: data, design, ncomp and keepX tuning, final model, CV performance
# R 4.3.3, mixOmics 6.26.0
# Manuscript items: Supplemental Table S17, Supplemental Figure S3 (with diablo_02_figures.R)
# Run: Rscript diablo_01_tune.R DATA_DIR OUT_DIR
#      DATA_DIR must contain 20proteins.csv and 6steroids.csv (see data/README.md)
# =====================================================================
suppressPackageStartupMessages({
  library(mixOmics)
  library(BiocParallel)
})

args <- commandArgs(trailingOnly = TRUE)
TAE_DIR <- if (length(args) >= 1) args[1] else Sys.getenv("TAE_DATA_DIR", "data")
OUT_DIR <- if (length(args) >= 2) args[2] else Sys.getenv("TAE_OUT_DIR", "outputs")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
TAE_DIR <- normalizePath(TAE_DIR)
setwd(OUT_DIR)
sink("01_diablo_tune_log.txt", split = TRUE)

NREP  <- 50      # repeats of 5-fold CV for design / ncomp / keepX tuning
NREP_FINAL <- 100 # repeats of 5-fold CV for the final model
FOLDS <- 5
BPP   <- SnowParam(workers = 12, RNGseed = 42)   # as run for the manuscript

# ---------------------------------------------------------------- data
prot <- read.csv(file.path(TAE_DIR, "20proteins.csv"), check.names = FALSE)
ster <- read.csv(file.path(TAE_DIR, "6steroids.csv"),  check.names = FALSE)
names(ster) <- gsub("/ ", "/", names(ster))               # "DHEA-S/ P5-S" -> "DHEA-S/P5-S"
names(ster) <- gsub("^20a-", "20\u03b1-", names(ster))     # 20a -> 20alpha
names(ster) <- gsub("/20a-", "/20\u03b1-", names(ster))
rownames(prot) <- as.character(prot$Sample)
rownames(ster) <- as.character(ster$Sample)
common <- intersect(rownames(prot), rownames(ster))
prot <- prot[common, ]; ster <- ster[common, ]
stopifnot(all(prot$ACC == ster$ACC))

X <- list(Proteomics = as.matrix(prot[, setdiff(names(prot), c("Sample", "ACC"))]),
          Steroids   = as.matrix(ster[, setdiff(names(ster), c("Sample", "ACC"))]))
Y <- factor(prot$ACC, levels = c("NFA", "ACC"))
cat("n =", length(Y), "\n"); print(table(Y))
cat("Proteins:", ncol(X$Proteomics), " Steroids:", ncol(X$Steroids), "\n")
cat("Missing values:", sum(is.na(X$Proteomics)), sum(is.na(X$Steroids)), "\n\n")

# ------------------------------------------- 1. block-block correlation (PLS)
pls12 <- pls(X$Proteomics, X$Steroids, ncomp = 1)
r_pls <- cor(pls12$variates$X[, 1], pls12$variates$Y[, 1])
cat("PLS (proteins vs steroids) comp1 correlation:", round(r_pls, 3), "\n\n")

# ------------------------------------------- 2. design choice (full block.plsda)
design_grid <- c(0, 0.1, 0.3, 0.5, 0.8, 1)
NCOMP_MAX <- 3
design_res <- list()
for (dv in design_grid) {
  dsg <- matrix(dv, 2, 2, dimnames = list(names(X), names(X))); diag(dsg) <- 0
  m <- block.plsda(X, Y, ncomp = NCOMP_MAX, design = dsg)
  set.seed(42)
  pf <- perf(m, validation = "Mfold", folds = FOLDS, nrepeat = NREP,
             dist = "centroids.dist", auc = TRUE, BPPARAM = BPP)
  ber <- pf$WeightedVote.error.rate$centroids.dist["Overall.BER", ]
  design_res[[as.character(dv)]] <- data.frame(design = dv, ncomp = seq_len(NCOMP_MAX),
                                               BER_weightedvote = as.numeric(ber))
  cat("design", dv, " BER (weighted vote, centroids):", round(ber, 4), "\n")
}
design_tab <- do.call(rbind, design_res)
best_design_row <- design_tab[which.min(design_tab$BER_weightedvote), ]
DESIGN <- best_design_row$design   # design with the lowest weighted-vote BER
cat("\nChosen design (lowest BER):", DESIGN, "(at ncomp", best_design_row$ncomp, ")\n\n")
design <- matrix(DESIGN, 2, 2, dimnames = list(names(X), names(X))); diag(design) <- 0

# ------------------------------------------- 3. ncomp (full model with chosen design)
m_full <- block.plsda(X, Y, ncomp = 5, design = design)
set.seed(42)
perf_full <- perf(m_full, validation = "Mfold", folds = FOLDS, nrepeat = NREP,
                  dist = "all", auc = TRUE, BPPARAM = BPP)
cat("Weighted-vote BER by ncomp (full model):\n")
print(round(sapply(perf_full$WeightedVote.error.rate, function(z) z["Overall.BER", ]), 4))
cat("\nchoice.ncomp (WeightedVote):\n"); print(perf_full$choice.ncomp$WeightedVote)
NCOMP_OPT <- perf_full$choice.ncomp$WeightedVote["Overall.BER", "centroids.dist"]
cat("Optimal ncomp (centroids.dist, t-test rule):", NCOMP_OPT, "\n")
NCOMP <- max(2, NCOMP_OPT)   # at least 2 components so that 2-D sample plots can be drawn
cat("ncomp fitted in final model:", NCOMP, "\n\n")

# ------------------------------------------- 4. keepX tuning
test.keepX <- list(Proteomics = c(2, 4, 6, 8, 10, 12, 15, 20),
                   Steroids   = c(1, 2, 3, 4, 5, 6))
set.seed(42)
tune_res <- tune.block.splsda(X, Y, ncomp = NCOMP, test.keepX = test.keepX,
                              design = design, validation = "Mfold", folds = FOLDS,
                              nrepeat = NREP, dist = "centroids.dist",
                              measure = "BER", BPPARAM = BPP)
keepX <- tune_res$choice.keepX
cat("Tuned keepX:\n"); print(keepX)
err_tab <- as.data.frame(tune_res$error.rate)
err_tab$keepX <- rownames(err_tab)
cat("\nBest 10 keepX combinations for comp 1 (mean BER):\n")
print(head(err_tab[order(err_tab$comp1), ], 10))

# ------------------------------------------- 5. final model and CV performance
final <- block.splsda(X, Y, ncomp = NCOMP, keepX = keepX, design = design)
set.seed(42)
perf_final <- perf(final, validation = "Mfold", folds = FOLDS, nrepeat = NREP_FINAL,
                   dist = "centroids.dist", auc = TRUE, BPPARAM = BPP)
cat("\nFinal model, ", NREP_FINAL, "x", FOLDS, "-fold CV\n", sep = "")
cat("Weighted-vote BER:\n"); print(perf_final$WeightedVote.error.rate$centroids.dist)
cat("Majority-vote BER:\n"); print(perf_final$MajorityVote.error.rate$centroids.dist)
cat("Per-block error rate (BER):\n"); print(lapply(perf_final$error.rate, function(z) z))
# NOTE: perf()$auc in mixOmics 6.26 is the AUC of each training-fold model on its own
# training data (auroc() without newdata), averaged over blocks: it is not out-of-fold.
# Out-of-fold AUC is therefore computed below with predict() on the held-out fold.
auc_mw <- function(score, y) {            # Mann-Whitney AUC, y = factor NFA/ACC
  r <- rank(score); n1 <- sum(y == "ACC"); n0 <- sum(y == "NFA")
  (sum(r[y == "ACC"]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
set.seed(42)
oof <- replicate(NREP_FINAL, {
  fold_id <- integer(length(Y))
  for (l in levels(Y)) { idx <- which(Y == l); fold_id[idx] <- sample(rep_len(1:FOLDS, length(idx))) }
  sc <- matrix(NA, length(Y), 3, dimnames = list(NULL, c("Weighted", "Proteomics", "Steroids")))
  for (f in 1:FOLDS) {
    te <- fold_id == f
    m  <- block.splsda(lapply(X, function(b) b[!te, ]), Y[!te], ncomp = 1,
                       keepX = lapply(keepX, `[`, 1), design = design)
    pr <- predict(m, newdata = lapply(X, function(b) b[te, ]), dist = "centroids.dist")
    sc[te, "Weighted"]   <- pr$WeightedPredict[, "ACC", 1]
    sc[te, "Proteomics"] <- pr$predict$Proteomics[, "ACC", 1]
    sc[te, "Steroids"]   <- pr$predict$Steroids[, "ACC", 1]
  }
  apply(sc, 2, auc_mw, y = Y)
})
cat("\nOut-of-fold AUC, comp 1 (", NREP_FINAL, " x ", FOLDS, "-fold CV): mean (SD)\n", sep = "")
print(round(cbind(mean = rowMeans(oof), SD = apply(oof, 1, sd)), 3))

# in-sample AUC (for reference only)
auc_in <- auroc(final, roc.comp = 1, plot = FALSE, print = FALSE)
cat("\nIn-sample AUC, comp 1:\n"); print(auc_in)

# correlations between block variates (pooled and within group)
vp <- final$variates$Proteomics; vs <- final$variates$Steroids
r_pooled <- cor(vp, vs)
center_within <- function(M, g) { for (l in levels(g)) M[g == l, ] <- scale(M[g == l, , drop = FALSE], scale = FALSE); M }
r_within <- cor(center_within(vp, Y), center_within(vs, Y))
cat("\nVariate correlation, pooled:\n"); print(round(r_pooled, 3))
cat("Variate correlation, within group (centred by class):\n"); print(round(r_within, 3))

cat("\nSelected variables:\n")
for (b in names(X)) for (k in seq_len(NCOMP)) {
  cat(b, "comp", k, ":", paste(selectVar(final, block = b, comp = k)[[b]]$name, collapse = ", "), "\n")
}

saveRDS(list(X = X, Y = Y, design_tab = design_tab, DESIGN = DESIGN, design = design,
             perf_full = perf_full, NCOMP_OPT = NCOMP_OPT, NCOMP = NCOMP,
             tune_res = tune_res, keepX = keepX, final = final, perf_final = perf_final,
             auc_in = auc_in, oof_auc = oof, r_pooled = r_pooled, r_within = r_within, r_pls = r_pls),
        "diablo_results.rds")
sink()
