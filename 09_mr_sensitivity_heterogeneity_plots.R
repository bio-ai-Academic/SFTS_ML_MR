# ============================================================
# 09_mr_sensitivity_heterogeneity_plots.R
# MR sensitivity & robustness:
# - Heterogeneity: Cochran's Q
# - Horizontal pleiotropy: MR-Egger intercept
# - Leave-one-out
# - Visualizations: scatter, SNP-level forest, LOO plot, funnel (optional)
#
# Input:
# - mr_results_step08/<path>/harmonised_data.csv
#
# Output (per path):
# - sensitivity/heterogeneity.csv
# - sensitivity/pleiotropy_egger_intercept.csv
# - sensitivity/leave_one_out.csv
# - plots/scatter_plot.png
# - plots/snp_forest_plot.png
# - plots/leave_one_out_plot.png
# - plots/funnel_plot.png (optional)
#
# Output (all paths):
# - mr_sensitivity_summary_all_paths.csv
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(TwoSampleMR)
  library(ggplot2)
})

# -----------------------------
# 0) Locate step08 results folder
# -----------------------------
STEP08_DIR <- "mr_results_step08"
if (!dir.exists(STEP08_DIR)) stop("Cannot find mr_results_step08 (run step 08 first).")

# Find all harmonised_data.csv files
harm_files <- list.files(
  path = STEP08_DIR,
  pattern = "harmonised_data\\.csv$",
  recursive = TRUE,
  full.names = TRUE
)

if (length(harm_files) == 0) stop("No harmonised_data.csv found under mr_results_step08.")

# -----------------------------
# 1) Helper: safe wrappers
# -----------------------------
safe_call <- function(expr) {
  tryCatch(expr, error = function(e) NULL)
}

save_plot_list <- function(plot_list, out_png, width = 7, height = 6, dpi = 300) {
  if (is.null(plot_list) || length(plot_list) == 0) return(FALSE)
  # TwoSampleMR plot functions return a list of ggplot objects
  g <- plot_list[[1]]
  ggsave(out_png, plot = g, width = width, height = height, dpi = dpi)
  TRUE
}

# -----------------------------
# 2) Run sensitivity for each path
# -----------------------------
summary_rows <- list()

for (hf in harm_files) {

  path_dir <- dirname(hf)  # mr_results_step08/<path_tag>
  message("\n=====================================================")
  message("Processing: ", path_dir)

  # Create output folders
  sens_dir <- file.path(path_dir, "sensitivity")
  plot_dir <- file.path(path_dir, "plots")
  dir.create(sens_dir, showWarnings = FALSE, recursive = TRUE)
  dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)

  dat_h <- read_csv(hf, show_col_types = FALSE)

  # Keep only SNPs used in MR (mr_keep=TRUE)
  dat_keep <- dat_h %>% filter(mr_keep == TRUE)

  # Extract labels for bookkeeping
  exposure_name <- unique(dat_keep$exposure)
  outcome_name  <- unique(dat_keep$outcome)
  exposure_id   <- unique(dat_keep$id.exposure)
  outcome_id    <- unique(dat_keep$id.outcome)

  exposure_name <- ifelse(length(exposure_name) > 0, exposure_name[1], NA_character_)
  outcome_name  <- ifelse(length(outcome_name) > 0, outcome_name[1], NA_character_)
  exposure_id   <- ifelse(length(exposure_id) > 0, exposure_id[1], NA_character_)
  outcome_id    <- ifelse(length(outcome_id) > 0, outcome_id[1], NA_character_)

  nsnp <- nrow(dat_keep)
  if (nsnp < 3) {
    warning("Too few SNPs after harmonisation (mr_keep). Skip most sensitivity tests.")
  }

  # -------------------------
  # 2.1 Heterogeneity (Cochran's Q)
  # -------------------------
  hetero <- safe_call(TwoSampleMR::mr_heterogeneity(dat_keep))
  if (!is.null(hetero)) {
    write_csv(hetero, file.path(sens_dir, "heterogeneity_cochranQ.csv"))
  }

  # -------------------------
  # 2.2 Pleiotropy (Egger intercept)
  # -------------------------
  pleio <- safe_call(TwoSampleMR::mr_pleiotropy_test(dat_keep))
  if (!is.null(pleio)) {
    write_csv(pleio, file.path(sens_dir, "pleiotropy_egger_intercept.csv"))
  }

  # -------------------------
  # 2.3 Leave-one-out
  # -------------------------
  loo <- NULL
  if (nsnp >= 3) {
    loo <- safe_call(TwoSampleMR::mr_leaveoneout(dat_keep))
    if (!is.null(loo)) {
      write_csv(loo, file.path(sens_dir, "leave_one_out.csv"))
    }
  }

  # -------------------------
  # 2.4 SNP-level estimates (single SNP) -> forest plot
  # -------------------------
  singlesnp <- NULL
  if (nsnp >= 2) {
    singlesnp <- safe_call(TwoSampleMR::mr_singlesnp(dat_keep))
    if (!is.null(singlesnp)) {
      write_csv(singlesnp, file.path(sens_dir, "single_snp_results.csv"))
    }
  }

  # -------------------------
  # 2.5 Plots
  # -------------------------
  # Scatter plot (SNP effects + MR regression lines)
  scat <- safe_call(TwoSampleMR::mr_scatter_plot(TwoSampleMR::mr(dat_keep), dat_keep))
  if (!is.null(scat)) {
    save_plot_list(scat, file.path(plot_dir, "scatter_plot.png"), width = 7.5, height = 6)
  }

  # SNP-level forest plot
  if (!is.null(singlesnp)) {
    fp <- safe_call(TwoSampleMR::mr_forest_plot(singlesnp))
    if (!is.null(fp)) {
      save_plot_list(fp, file.path(plot_dir, "snp_forest_plot.png"), width = 7.5, height = 7)
    }
  }

  # Leave-one-out plot
  if (!is.null(loo)) {
    lp <- safe_call(TwoSampleMR::mr_leaveoneout_plot(loo))
    if (!is.null(lp)) {
      save_plot_list(lp, file.path(plot_dir, "leave_one_out_plot.png"), width = 7.5, height = 7)
    }
  }

  # Funnel plot (optional, often used for pleiotropy visualization)
  if (!is.null(singlesnp)) {
    fun <- safe_call(TwoSampleMR::mr_funnel_plot(singlesnp))
    if (!is.null(fun)) {
      save_plot_list(fun, file.path(plot_dir, "funnel_plot.png"), width = 7.5, height = 6)
    }
  }

  # -------------------------
  # 2.6 Build per-path summary row
  # -------------------------
  # Extract key p-values if available
  q_p_ivw <- NA_real_
  q_p_egger <- NA_real_
  if (!is.null(hetero) && nrow(hetero) > 0) {
    # hetero has columns: method, Q, Q_df, Q_pval
    if ("Q_pval" %in% colnames(hetero)) {
      tmp_ivw <- hetero %>% filter(str_detect(method, "Inverse variance weighted|IVW"))
      if (nrow(tmp_ivw) > 0) q_p_ivw <- tmp_ivw$Q_pval[1]
      tmp_eg  <- hetero %>% filter(str_detect(method, "MR Egger|Egger"))
      if (nrow(tmp_eg) > 0) q_p_egger <- tmp_eg$Q_pval[1]
    }
  }

  egger_intercept_p <- NA_real_
  if (!is.null(pleio) && nrow(pleio) > 0 && "pval" %in% colnames(pleio)) {
    egger_intercept_p <- pleio$pval[1]
  }

  summary_rows[[length(summary_rows) + 1]] <- tibble(
    exposure = exposure_name,
    outcome  = outcome_name,
    exposure_id = exposure_id,
    outcome_id  = outcome_id,
    nsnp_keep = nsnp,
    cochranQ_p_ivw = q_p_ivw,
    cochranQ_p_egger = q_p_egger,
    egger_intercept_p = egger_intercept_p,
    outputs_dir = path_dir
  )

  message("Saved sensitivity tables and plots under: ", path_dir)
}

# -----------------------------
# 3) Save overall summary table
# -----------------------------
summary_df <- bind_rows(summary_rows)
write_csv(summary_df, file.path(STEP08_DIR, "mr_sensitivity_summary_all_paths.csv"))

message("\n=====================================================")
message("Saved overall summary: mr_results_step08/mr_sensitivity_summary_all_paths.csv")
message("Done.")
