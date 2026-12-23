plot_circles <- function(train, fits, scores, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(path, width = 1800, height = 1104, res = 160)
  } else {
    png(path, width = 1800, height = 1104, res = 160)
  }
  on.exit(dev.off())
  ink <- "#132E42"
  muted <- "#486070"
  blue <- "#12668A"
  orange <- "#B34C19"
  par(mar = rep(0, 4), family = "sans", xaxs = "i", yaxs = "i", fg = ink)
  plot.new()
  plot.window(c(0, 15), c(0, 9.2))
  label <- function(x, y, s, size = 1, bold = FALSE, color = ink, align = 0)
    text(x, y, s, col = color, cex = size, font = if (bold) 2 else 1,
         adj = c(align, 0.5))
  label(0.56, 8.63, "What changes when we keep just eight centers?", 1.62, TRUE)
  label(0.57, 8.09, "Both models use all 64 training labels. The contour marks a predicted probability of 0.5.", 1.02, color = muted)
  lim <- 2.22
  axis <- seq(-lim, lim, length.out = 173)
  grid <- as.matrix(expand.grid(x1 = axis, x2 = axis))
  cols <- colorRampPalette(c("#AED9E6", "#F9FBFB", "#F6D4BF"))(100)
  for (i in seq_along(fits)) {
    model <- fits[[i]]
    x0 <- c(0.58, 7.82)[i]
    mid <- x0 + 3.19
    x <- axis * 2.63 / lim + mid
    y <- axis * 2.63 / lim + 3.84
    prob <- matrix(predict(model, grid), nrow = length(axis))
    label(x0, 7.45, c("Kernel logistic regression", "Import vector machine")[i], 1.12, TRUE)
    label(x0 + 6.45, 7.45, paste(scores[i, "centers"], "centers"), 0.99, TRUE, blue, 1)
    label(x0, 6.98, sprintf("%d errors in 400 test cases   /   %.2f%% test error",
                              scores[i, "errors"], 100 * scores[i, "test_error"]), 0.97, color = muted)
    image(x, y, prob, col = cols, zlim = 0:1, useRaster = TRUE, add = TRUE)
    contour(x, y, prob, levels = 0.5, add = TRUE, drawlabels = FALSE, col = ink, lwd = 2.6)
    px <- train$x[, 1] * 2.63 / lim + mid
    py <- train$x[, 2] * 2.63 / lim + 3.84
    points(px, py, pch = ifelse(train$y == 0, 21, 24), col = "white",
           bg = ifelse(train$y == 0, blue, orange), cex = 1.23, lwd = 1.1)
    if (i == 2L) {
      ids <- model$S_ind
      points(px[ids], py[ids], pch = 1, cex = 2.03, lwd = 1.8, col = ink)
    }
    rect(min(x), min(y), max(x), max(y), border = "#CFDBDF")
  }
  points(c(1.71, 5.76, 10.43), rep(0.57, 3), pch = c(21, 24, 1),
         bg = c(blue, orange, NA), col = c(blue, orange, ink), cex = 1.24, lwd = 2)
  label(2.00, 0.57, "Inner class", 0.97)
  label(6.05, 0.57, "Outer class", 0.97)
  label(10.72, 0.57, "Selected center", 0.97)
}
