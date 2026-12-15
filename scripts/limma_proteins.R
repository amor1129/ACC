# Differential protein abundance, ACC vs NFA (Olink Explore HT NPX), as described in the Methods:
# limma linear model ~ Group + Age + Sex + Center, matched pair as a random-effect block
# (duplicateCorrelation, consensus intra-pair correlation), empirical Bayes moderation,
# Benjamini-Hochberg FDR. Differentially abundant: FDR < 0.05 and |fold change| > 1.5 (|log2FC| > log2(1.5)).
#
# Manuscript items: Figure 1(a) counts (805 proteins: 42 higher, 763 lower in ACC), Supplemental Table S6
# (input to the plasma-detectability filter), Supplemental Table S29; with --restricted, Figure 3(a)
# (29 ACC without overt hormone excess and their 29 matched NFA).
#
# Usage: Rscript limma_proteins.R DATA_DIR OUT_DIR [--restricted]
# Input : DATA_DIR/HB00014631_MAD_filtered.csv (Sample, Group, Pair.ID, Center, Sex, Age, then NPX of the
#         4860 proteins retained after the MAD filter); with --restricted also
#         DATA_DIR/NF_subset_inputs/subset_key.csv (rn, hormone; NFAI = ACC without overt hormone excess).
# Output: OUT_DIR/limma_full_cohort.csv or OUT_DIR/limma_restricted_cohort.csv
# Tested with R 4.3.3 and limma 3.58.
suppressPackageStartupMessages(library(limma))
args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else Sys.getenv("TAE_DATA_DIR", "data")
out_dir  <- if (length(args) >= 2) args[2] else Sys.getenv("TAE_OUT_DIR", "outputs")
restricted <- "--restricted" %in% args
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

data <- read.csv(file.path(data_dir, "HB00014631_MAD_filtered.csv"), check.names = FALSE)
meta <- data[, 1:6]
if (restricted) {
  key <- read.csv(file.path(data_dir, "NF_subset_inputs", "subset_key.csv"))
  pairs <- unique(meta$Pair.ID[meta$Group == "ACC" & meta$Sample %in% key$rn[key$hormone == "NFAI"]])
  keep <- meta$Pair.ID %in% pairs
  data <- data[keep, ]; meta <- meta[keep, ]
}
mat <- t(as.matrix(data[, 7:ncol(data)]))
colnames(mat) <- meta$Sample
meta$Group  <- factor(meta$Group, levels = c("NFA", "ACC"))
meta$Sex    <- factor(meta$Sex)
meta$Center <- factor(meta$Center)

design <- model.matrix(~ Group + Age + Sex + Center, data = meta)
dc  <- duplicateCorrelation(mat, design, block = meta$Pair.ID)
fit <- eBayes(lmFit(mat, design, block = meta$Pair.ID, correlation = dc$consensus))
res <- topTable(fit, coef = "GroupACC", number = Inf, sort.by = "P")
res$significant <- res$adj.P.Val < 0.05 & abs(res$logFC) > log2(1.5)

cat(sprintf("n = %d (%d ACC), proteins = %d, consensus intra-pair correlation = %.4f\n",
            ncol(mat), sum(meta$Group == "ACC"), nrow(mat), dc$consensus))
cat(sprintf("differentially abundant: %d (%d higher, %d lower in ACC)\n", sum(res$significant),
            sum(res$significant & res$logFC > 0), sum(res$significant & res$logFC < 0)))
out <- file.path(out_dir, if (restricted) "limma_restricted_cohort.csv" else "limma_full_cohort.csv")
write.csv(res, out)
cat("saved", out, "\n")
