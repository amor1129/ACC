# =====================================================================
# DIABLO (mixOmics block.splsda) — ACC vs NFA
# Step 2: figures (600 dpi, LZW TIFF; no titles; top/right spines removed)
# Needs diablo_results.rds from diablo_01_tune.R
# =====================================================================
suppressPackageStartupMessages({
  library(mixOmics); library(ggplot2); library(ragg); library(patchwork)
})
# Run: Rscript diablo_02_figures.R OUT_DIR   (OUT_DIR as given to diablo_01_tune.R)
args <- commandArgs(trailingOnly = TRUE)
OUT_DIR <- if (length(args) >= 1) args[1] else Sys.getenv("TAE_OUT_DIR", "outputs")
setwd(OUT_DIR)
res <- readRDS("diablo_results.rds")
X <- res$X; Y <- res$Y; final <- res$final; NCOMP <- res$NCOMP

COL_GRP <- c(ACC = "#4878CF", NFA = "#E9A84C")          # same colours as the previous figure
COL_BLK <- c(Proteomics = "#E9A84C", Steroids = "#4878CF")
COL_COR <- c(pos = "#C44E52", neg = "#457B9D")
FONT <- "Arial"

theme_pub <- theme_classic(base_size = 11, base_family = FONT) +
  theme(axis.line = element_line(linewidth = 0.4), axis.ticks = element_line(linewidth = 0.4),
        axis.text = element_text(colour = "black"), legend.title = element_blank(),
        strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
        plot.title = element_blank())

save_tiff <- function(p, file, w, h) {
  agg_tiff(file, width = w, height = h, units = "in", res = 600, compression = "lzw")
  print(p); invisible(dev.off())
}
base_tiff <- function(file, w, h, expr) {
  agg_tiff(file, width = w, height = h, units = "in", res = 600, compression = "lzw")
  op <- par(family = FONT); on.exit({ par(op); dev.off() })
  force(expr)
}

ev <- final$prop_expl_var
# ------------------------------------------------------------- A. sample plots
dfA <- do.call(rbind, lapply(names(X), function(b) {
  v <- final$variates[[b]]
  data.frame(block = b, c1 = v[, 1], c2 = v[, 2], group = Y)
}))
dfA$block <- factor(dfA$block, levels = names(X))
pA <- ggplot(dfA, aes(c1, c2, colour = group)) +
  geom_hline(yintercept = 0, colour = "grey80", linetype = "dashed", linewidth = 0.3) +
  geom_vline(xintercept = 0, colour = "grey80", linetype = "dashed", linewidth = 0.3) +
  stat_ellipse(type = "norm", level = 0.95, linewidth = 0.6) +
  geom_point(size = 1.6, alpha = 0.85) +
  facet_wrap(~block, scales = "free") +
  scale_colour_manual(values = COL_GRP, breaks = c("ACC", "NFA")) +
  labs(x = "Component 1", y = "Component 2") + theme_pub +
  theme(legend.position = "top")
save_tiff(pA, "PanelA_sample_plot.tiff", 6.5, 3.4)

# ------------------------------------------------------------- B. block correlation (comp 1)
dfB <- data.frame(p = final$variates$Proteomics[, 1], s = final$variates$Steroids[, 1], group = Y)
rp <- cor(dfB$p, dfB$s)
rw <- res$r_within[1, 1]
pB <- ggplot(dfB, aes(p, s, colour = group)) +
  geom_point(size = 1.6, alpha = 0.85) +
  scale_colour_manual(values = COL_GRP, breaks = c("ACC", "NFA")) +
  annotate("text", x = -Inf, y = Inf, hjust = -0.08, vjust = 1.3, family = FONT, size = 3.5,
           label = sprintf("Pooled r = %.2f", rp)) +
  annotate("text", x = -Inf, y = Inf, hjust = -0.08, vjust = 3.0, family = FONT, size = 3.5,
           label = sprintf("Within-group r = %.2f", rw)) +
  labs(x = "Proteomics component 1", y = "Steroids component 1") + theme_pub +
  theme(legend.position = "right")
save_tiff(pB, "PanelB_block_correlation.tiff", 4.2, 3.4)

# ------------------------------------------------------------- C. circos plot
# Correlations are the mixOmics circosPlot similarity matrix (variables projected on the
# block components, comp 1:NCOMP); drawn in ggplot so that no title/legend text is added.
CUTOFF <- 0.5
pdf(NULL); simMat <- circosPlot(final, cutoff = CUTOFF, comp = 1:NCOMP); invisible(dev.off())
sv <- colnames(X$Steroids); pv <- colnames(X$Proteomics)
ord_p <- names(sort(final$loadings$Proteomics[, 1]))      # order proteins by comp-1 loading
vars <- c(sv, ord_p); blk <- c(rep("Steroids", length(sv)), rep("Proteomics", length(pv)))
nV <- length(vars); gap <- 2                                 # gaps between the two blocks
pos <- c(seq_along(sv), length(sv) + gap + seq_along(pv)); tot <- max(pos) + gap
ang <- pi / 2 - 2 * pi * (pos - 0.5) / tot                    # clockwise from 12 o'clock
nodes <- data.frame(var = vars, block = blk, a = ang, x = cos(ang), y = sin(ang))
med_hi <- sapply(seq_len(nV), function(k) {
  v <- X[[blk[k]]][, vars[k]]; m <- tapply(v, Y, median); names(m)[which.max(m)] })
nodes$contrib <- med_hi
links <- expand.grid(s = sv, p = pv, stringsAsFactors = FALSE)
links$r <- mapply(function(a, b) simMat[a, b], links$s, links$p)
links <- links[abs(links$r) >= CUTOFF, ]
bez <- do.call(rbind, lapply(seq_len(nrow(links)), function(i) {
  a <- nodes[nodes$var == links$s[i], ]; b <- nodes[nodes$var == links$p[i], ]
  t <- seq(0, 1, length.out = 60); k <- 0.95
  data.frame(id = i, x = (1 - t)^2 * a$x * k + t^2 * b$x * k, y = (1 - t)^2 * a$y * k + t^2 * b$y * k,
             r = links$r[i], sign = ifelse(links$r[i] > 0, "Positive", "Negative"))
}))
lab <- nodes; deg <- lab$a * 180 / pi
lab$hjust <- ifelse(cos(lab$a) < 0, 1, 0); lab$rot <- ifelse(cos(lab$a) < 0, deg + 180, deg)
pC <- ggplot() +
  geom_path(data = bez, aes(x, y, group = id, colour = sign, linewidth = abs(r)), alpha = 0.6, lineend = "round") +
  geom_point(data = nodes, aes(x, y, fill = block), shape = 21, size = 3.2, colour = "white", stroke = 0.2) +
  geom_point(data = nodes, aes(1.09 * x, 1.09 * y, fill = contrib), shape = 22, size = 2.2, colour = "white", stroke = 0.2) +
  geom_text(data = lab, aes(1.17 * x, 1.17 * y, label = var, hjust = hjust, angle = rot),
            family = FONT, size = 2.9, fontface = ifelse(lab$block == "Steroids", "bold", "plain")) +
  scale_colour_manual(values = c(Positive = unname(COL_COR["pos"]), Negative = unname(COL_COR["neg"])),
                      name = NULL, labels = c(Negative = "Negative correlation", Positive = "Positive correlation")) +
  scale_fill_manual(values = c(COL_BLK, ACC = unname(COL_GRP["ACC"]), NFA = unname(COL_GRP["NFA"])),
                    breaks = c("Proteomics", "Steroids", "ACC", "NFA"),
                    labels = c("Proteomics", "Steroids", "Higher in ACC", "Higher in NFA"), name = NULL) +
  scale_linewidth(range = c(0.3, 1.4), guide = "none") +
  coord_equal(xlim = c(-1.75, 1.75), ylim = c(-1.75, 1.75)) + theme_void(base_family = FONT) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.text = element_text(size = 9)) +
  guides(fill = guide_legend(nrow = 1, override.aes = list(shape = c(21, 21, 22, 22), size = 3)),
         colour = guide_legend(nrow = 1))
save_tiff(pC, "PanelC_circos.tiff", 6, 6.6)
write.csv(links, "PanelC_circos_links.csv", row.names = FALSE)
cat("Circos links |r| >=", CUTOFF, ":", nrow(links), "of", length(sv) * length(pv),
    " (positive", sum(links$r > 0), ", negative", sum(links$r < 0), ")\n")

# ------------------------------------------------------------- D. clustered image map
# Same data and clustering as mixOmics::cimDiablo (scaled X of the selected variables,
# comp 1:NCOMP, trimmed to [-3, 3], cim() defaults: Euclidean distance, complete linkage).
# cim() is called directly because cimDiablo 6.26 labels the row legend in alphabetical
# order while colouring rows in factor-level order, which mislabels ACC/NFA.
sel <- lapply(names(X), function(b) rowSums(final$loadings[[b]][, 1:NCOMP, drop = FALSE] != 0) > 0)
names(sel) <- names(X)
XDat <- do.call(cbind, lapply(names(X), function(b) final$X[[b]][, sel[[b]], drop = FALSE]))
XDat[XDat > 3] <- 3; XDat[XDat < -3] <- -3
blk_of <- rep(names(X), sapply(sel, sum))
base_tiff("PanelD_CIM.tiff", 7, 6.5, {
  cim(XDat, row.names = FALSE, col.names = TRUE, margins = c(9, 2),
      row.sideColors = unname(COL_GRP[as.character(Y)]),
      col.sideColors = unname(COL_BLK[blk_of]),
      legend = list(legend = c("ACC", "NFA", "Proteomics", "Steroids"),
                    col = unname(c(COL_GRP["ACC"], COL_GRP["NFA"], COL_BLK["Proteomics"], COL_BLK["Steroids"])),
                    title = NULL, cex = 0.8, x = "bottomleft"),
      title = NULL, xlab = NULL, ylab = NULL)
})

# ------------------------------------------------------------- E. Spearman heatmaps (pooled / within group)
center_within <- function(M, g) { for (l in levels(g)) M[g == l, ] <- scale(M[g == l, , drop = FALSE], scale = FALSE); M }
spear <- function(P, S) {
  r <- cor(S, P, method = "spearman")
  pv <- outer(seq_len(ncol(S)), seq_len(ncol(P)), Vectorize(function(i, j)
    suppressWarnings(cor.test(S[, i], P[, j], method = "spearman"))$p.value))
  fdr <- matrix(p.adjust(pv, "BH"), nrow(pv))
  data.frame(steroid = rep(colnames(S), ncol(P)), protein = rep(colnames(P), each = ncol(S)),
             rho = as.vector(r), fdr = as.vector(fdr))
}
E_pool <- spear(X$Proteomics, X$Steroids); E_pool$set <- "Pooled"
E_with <- spear(center_within(X$Proteomics, Y), center_within(X$Steroids, Y)); E_with$set <- "Within diagnostic group"
dfE <- rbind(E_pool, E_with)
dfE$set <- factor(dfE$set, levels = c("Pooled", "Within diagnostic group"))
dfE$protein <- factor(dfE$protein, levels = colnames(X$Proteomics))
dfE$steroid <- factor(dfE$steroid, levels = rev(colnames(X$Steroids)))
dfE$lab <- ifelse(dfE$fdr < 0.05, "*", "")
pE <- ggplot(dfE, aes(protein, steroid, fill = rho)) +
  geom_tile(colour = "white", linewidth = 0.3) +
  geom_text(aes(label = lab), size = 3.5, vjust = 0.75) +
  facet_wrap(~set, ncol = 1) +
  scale_fill_gradient2(low = COL_COR["neg"], mid = "white", high = COL_COR["pos"], limits = c(-1, 1),
                       name = "Spearman \u03c1") +
  labs(x = NULL, y = NULL) + theme_pub +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), axis.line = element_blank(),
        axis.ticks = element_blank(), legend.title = element_text(size = 10))
save_tiff(pE, "PanelE_spearman_heatmap.tiff", 7, 5.2)
write.csv(dfE, "PanelE_spearman_values.csv", row.names = FALSE)
cat("Spearman pairs FDR<0.05: pooled", sum(E_pool$fdr < 0.05), " within", sum(E_with$fdr < 0.05),
    "; |rho|>=0.30: pooled", sum(abs(E_pool$rho) >= 0.3), " within", sum(abs(E_with$rho) >= 0.3), "\n")

# ------------------------------------------------------------- F. loadings, comp 1 (contrib = max, median)
dfF <- do.call(rbind, lapply(names(X), function(b) {
  ld <- final$loadings[[b]][, 1]; ld <- ld[ld != 0]
  med <- sapply(names(ld), function(v) tapply(X[[b]][, v], Y, median))
  contrib <- levels(Y)[apply(med, 2, which.max)]
  data.frame(block = b, variable = names(ld), loading = as.numeric(ld), contrib = contrib)
}))
dfF$block <- factor(dfF$block, levels = names(X))
dfF <- dfF[order(dfF$block, -abs(dfF$loading)), ]
dfF$variable <- factor(dfF$variable, levels = rev(unique(dfF$variable)))
pF <- ggplot(dfF, aes(loading, variable, fill = contrib)) +
  geom_col(width = 0.72) + geom_vline(xintercept = 0, linewidth = 0.4) +
  facet_grid(block ~ ., scales = "free_y", space = "free_y") +
  scale_fill_manual(values = COL_GRP, breaks = c("ACC", "NFA"), labels = c("Higher in ACC", "Higher in NFA")) +
  labs(x = "Loading weight (component 1)", y = NULL) + theme_pub +
  theme(legend.position = "bottom")
save_tiff(pF, "PanelF_loadings_comp1.tiff", 4.6, 1.2 + 0.22 * nrow(dfF))
write.csv(dfF, "PanelF_loadings_comp1.csv", row.names = FALSE)

# ------------------------------------------------------------- S. tuning diagnostics
dt <- res$design_tab
pS1 <- ggplot(dt, aes(ncomp, BER_weightedvote, colour = factor(design))) +
  geom_line() + geom_point() + scale_x_continuous(breaks = 1:3) +
  labs(x = "Number of components", y = "Balanced error rate", colour = "Design") +
  theme_pub + theme(legend.title = element_text())
pf <- res$perf_full
berS <- do.call(rbind, lapply(names(pf$WeightedVote.error.rate), function(d)
  data.frame(dist = d, ncomp = seq_len(ncol(pf$WeightedVote.error.rate[[d]])),
             BER = as.numeric(pf$WeightedVote.error.rate[[d]]["Overall.BER", ]))))
pS2 <- ggplot(berS, aes(ncomp, BER, colour = dist)) + geom_line() + geom_point() +
  labs(x = "Number of components", y = "Balanced error rate") + theme_pub
save_tiff(pS1 + pS2, "Tuning_design_ncomp.tiff", 8, 3.2)

cat("Figures written to", OUT_DIR, "\n")
