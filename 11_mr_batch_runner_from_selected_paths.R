# ============================================================
# 11_mr_batch_runner_from_selected_paths.R
# Batch MR runner driven by selected pathway lists:
# - Read selected triads (met -> inflamm -> CD8) and inflamm -> CD8
# - Run MR: multi-method + MR-PRESSO + sensitivity + plots
# - Auto-switch IL-10 dataset if pleiotropy detected
#
# Inputs:
# - gwas_dataset_mapping_validated.csv
# - selected_6_paths_for_mr.csv
# - selected_infl_to_cd8_paths.csv
# - (optional) iv_<EXPOSURE>.csv from step 07
#
# Outputs:
# - mr_batch_step11/<path_tag>/ ... (tables + plots)
# - mr_batch_step11/summary_all_paths.csv
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(tidyr)
  library(TwoSampleMR)
  library(MRPRESSO)
  library(ggplot2)
})

# -----------------------------
# 0) Global settings
# -----------------------------
MAP_PATH   <- "gwas_dataset_mapping_validated.csv"
PATH6_CSV  <- "selected_6_paths_for_mr.csv"
INFLCD8_CSV<- "selected_infl_to_cd8_paths.csv"

OUTDIR <- "mr_batch_step11"
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

# Instrument selection parameters (match your Methods)
P_THRESHOLD <- 5e-05
CLUMP_KB <- 10000
CLUMP_R2 <- 0.001
F_THRESHOLD <- 10

# MR methods
MR_METHODS <- c(
  "mr_ivw",
  "mr_egger_regression",
  "mr_weighted_median",
  "mr_simple_mode",
  "mr_weighted_mode"
)

# MR-PRESSO settings
PRESSO_NB_DISTR <- 1000
PRESSO_SIG <- 0.05

# IL-10 dataset switching
IL10_DEFAULT <- "prot-a-1464"
IL10_ALT     <- "ebi-a-GCST004444"
PLEIO_TRIGGER_P <- 0.05

# Optional: run PhenoScanner during auto-IV building (OFF by default here)
RUN_PHENOSCANNER <- FALSE

# -----------------------------
# 1) Load mapping + pathway lists
# -----------------------------
stopifnot(file.exists(MAP_PATH), file.exists(PATH6_CSV), file.exists(INFLCD8_CSV))

map <- read_csv(MAP_PATH, show_col_types = FALSE)
paths6 <- read_csv(PATH6_CSV, show_col_types = FALSE)
paths3 <- read_csv(INFLCD8_CSV, show_col_types = FALSE)

# Standardize column names just in case
# paths6: metabolic, inflamm, immune
# paths3: inflamm, immune
if (!all(c("metabolic","inflamm","immune") %in% colnames(paths6))) {
  stop("selected_6_paths_for_mr.csv must contain columns: metabolic, inflamm, immune")
}
if (!all(c("inflamm","immune") %in% colnames(paths3))) {
  stop("selected_infl_to_cd8_paths.csv must contain columns: inflamm, immune")
}

# Helper: get GWAS id by phenotype label
get_id <- function(phenotype_key) {
  x <- map %>% filter(phenotype == phenotype_key) %>% pull(chosen_id) %>% unique()
  x <- x[!is.na(x) & x != ""]
  if (length(x) == 0) return(NA_character_)
  x[1]
}

# -----------------------------
# 2) Utility: R2/F (minimal, for auto-IV)
# -----------------------------
`%||%` <- function(a, b) if (!is.null(a) && length(a) > 0) a else b

calc_r2_per_snp <- function(beta, se, eaf, n) {
  eaf <- pmin(pmax(eaf, 1e-6), 1 - 1e-6)
  num <- 2 * eaf * (1 - eaf) * (beta^2)
  den <- num + 2 * eaf * (1 - eaf) * (se^2) * n
  num / den
}

calc_f_stat <- function(r2_total, n, k) {
  if (is.na(r2_total) || is.na(n) || is.na(k) || k <= 0) return(NA_real_)
  (r2_total * (n - k - 1)) / (k * (1 - r2_total))
}

# -----------------------------
# 3) Auto-build IV file if missing
# -----------------------------
build_iv_file <- function(exposure_name, exposure_id, out_file) {

  message("  [IV] Building instruments for ", exposure_name, " (", exposure_id, ")")

  inst <- tryCatch(
    TwoSampleMR::extract_instruments(outcomes = exposure_id, p1 = P_THRESHOLD, clump = FALSE),
    error = function(e) NULL
  )
  if (is.null(inst) || nrow(inst) == 0) {
    warning("  [IV] No instruments found for ", exposure_name)
    return(FALSE)
  }

  inst <- TwoSampleMR::clump_data(
    inst,
    clump_kb = CLUMP_KB,
    clump_r2 = CLUMP_R2,
    clump_p1 = 1
  )

  # compute F_total if possible, otherwise fallback to per-SNP Wald F
  if (!("eaf.exposure" %in% colnames(inst))) inst$eaf.exposure <- NA_real_
  if (!("samplesize.exposure" %in% colnames(inst))) inst$samplesize.exposure <- NA_real_

  inst <- inst %>% mutate(
    r2_snp = calc_r2_per_snp(beta.exposure, se.exposure, eaf.exposure, samplesize.exposure),
    F_wald = (beta.exposure^2) / (se.exposure^2)
  )

  r2_total <- sum(inst$r2_snp, na.rm = TRUE)
  n_exp <- suppressWarnings(as.numeric(inst$samplesize.exposure[which.max(inst$samplesize.exposure)]))
  k <- nrow(inst)
  F_total <- calc_f_stat(r2_total, n_exp, k)

  inst <- inst %>% mutate(r2_total = r2_total, F_total = F_total)

  if (!is.na(F_total) && F_total <= F_THRESHOLD) {
    warning("  [IV] Weak instruments suspected (F_total <= 10) for ", exposure_name, ". Continue but flag.")
  }
  if (is.na(F_total)) {
    inst <- inst %>% filter(F_wald > F_THRESHOLD)
  }

  # Save minimal IV table (SNP list + exposure id)
  iv_out <- inst %>%
    transmute(
      exposure = exposure_name,
      id.exposure = exposure_id,
      SNP,
      beta.exposure, se.exposure, pval.exposure,
      effect_allele.exposure, other_allele.exposure,
      eaf.exposure, samplesize.exposure,
      r2_snp, r2_total, F_total, F_wald
    ) %>%
    distinct()

  write_csv(iv_out, out_file)
  TRUE
}

# -----------------------------
# 4) MR core runners
# -----------------------------
mr_to_or <- function(mr_res) {
  mr_res %>%
    mutate(
      OR = exp(b),
      OR_lci95 = exp(b - 1.96 * se),
      OR_uci95 = exp(b + 1.96 * se)
    )
}

safe_call <- function(expr) tryCatch(expr, error = function(e) NULL)

run_presso <- function(dat_h) {
  dat2 <- dat_h %>%
    filter(mr_keep == TRUE) %>%
    filter(!is.na(beta.exposure), !is.na(beta.outcome), !is.na(se.exposure), !is.na(se.outcome))

  if (nrow(dat2) < 4) return(list(ok = FALSE, msg = "Not enough SNPs for MR-PRESSO (<4).", obj = NULL))

  obj <- tryCatch(
    MRPRESSO::mr_presso(
      BetaOutcome = "beta.outcome",
      BetaExposure = "beta.exposure",
      SdOutcome = "se.outcome",
      SdExposure = "se.exposure",
      OUTLIERtest = TRUE,
      DISTORTIONtest = TRUE,
      data = dat2,
      NbDistribution = PRESSO_NB_DISTR,
      SignifThreshold = PRESSO_SIG
    ),
    error = function(e) e
  )

  if (inherits(obj, "error")) return(list(ok = FALSE, msg = obj$message, obj = NULL))
  list(ok = TRUE, msg = "OK", obj = obj)
}

save_plot_list <- function(plot_list, out_png, width = 7.5, height = 6.5, dpi = 300) {
  if (is.null(plot_list) || length(plot_list) == 0) return(FALSE)
  g <- plot_list[[1]]
  ggsave(out_png, plot = g, width = width, height = height, dpi = dpi)
  TRUE
}

run_one_path <- function(exposure_name, exposure_id, outcome_name, outcome_id, path_label) {

  message("\n-----------------------------------------------------")
  message("Running path: ", path_label)
  message("Exposure: ", exposure_name, "  [", exposure_id, "]")
  message("Outcome:  ", outcome_name,  "  [", outcome_id, "]")

  # Prepare folder
  tag <- paste0(
    gsub("[^A-Za-z0-9]+","_", exposure_name), "__to__",
    gsub("[^A-Za-z0-9]+","_", outcome_name), "__",
    outcome_id
  )
  path_dir <- file.path(OUTDIR, tag)
  dir.create(path_dir, showWarnings = FALSE, recursive = TRUE)
  dir.create(file.path(path_dir, "plots"), showWarnings = FALSE, recursive = TRUE)

  # Ensure IV file exists
  iv_file <- paste0("iv_", exposure_name, ".csv")
  if (!file.exists(iv_file)) {
    ok <- build_iv_file(exposure_name, exposure_id, iv_file)
    if (!ok) return(NULL)
  }

  iv <- read_csv(iv_file, show_col_types = FALSE)
  snps <- unique(iv$SNP)

  # Ensure exposure data contains allele info; if not, re-extract by SNP list
  if (!all(c("effect_allele.exposure","other_allele.exposure") %in% colnames(iv))) {
    exp_dat <- safe_call(TwoSampleMR::extract_outcome_data(snps = snps, outcomes = exposure_id))
    # NOTE: extract_outcome_data returns outcome-style columns; better to re-extract instruments:
    exp_dat <- safe_call(TwoSampleMR::extract_instruments(outcomes = exposure_id, p1 = P_THRESHOLD, clump = FALSE))
    if (is.null(exp_dat)) return(NULL)
    exp_dat <- exp_dat %>% filter(SNP %in% snps)
  } else {
    # We still re-extract from OpenGWAS to ensure consistent allele harmonisation
    exp_dat <- safe_call(TwoSampleMR::extract_instruments(outcomes = exposure_id, p1 = P_THRESHOLD, clump = FALSE))
    if (is.null(exp_dat)) return(NULL)
    exp_dat <- exp_dat %>% filter(SNP %in% snps)
  }

  # Outcome data
  out_dat <- safe_call(TwoSampleMR::extract_outcome_data(snps = exp_dat$SNP, outcomes = outcome_id))
  if (is.null(out_dat) || nrow(out_dat) == 0) {
    warning("No outcome data. Skip: ", path_label)
    return(NULL)
  }

  # Harmonise
  dat_h <- safe_call(TwoSampleMR::harmonise_data(exp_dat, out_dat, action = 2))
  if (is.null(dat_h) || nrow(dat_h) == 0) return(NULL)

  write_csv(dat_h, file.path(path_dir, "harmonised_data.csv"))

  n_keep <- sum(dat_h$mr_keep, na.rm = TRUE)

  # MR multi-method
  mr_res <- safe_call(TwoSampleMR::mr(dat_h, method_list = MR_METHODS))
  if (is.null(mr_res)) return(NULL)

  mr_res_or <- mr_to_or(mr_res) %>%
    mutate(
      exposure_name = exposure_name,
      outcome_name = outcome_name,
      outcome_id = outcome_id,
      path_label = path_label,
      n_snps_keep = n_keep
    ) %>%
    select(exposure_name, outcome_name, outcome_id, path_label,
           method, nsnp, b, se, pval, OR, OR_lci95, OR_uci95, n_snps_keep)

  write_csv(mr_res_or, file.path(path_dir, "mr_multimethod_results.csv"))

  # Heterogeneity
  hetero <- safe_call(TwoSampleMR::mr_heterogeneity(dat_h %>% filter(mr_keep == TRUE)))
  if (!is.null(hetero)) write_csv(hetero, file.path(path_dir, "heterogeneity_cochranQ.csv"))

  # Pleiotropy (Egger intercept)
  pleio <- safe_call(TwoSampleMR::mr_pleiotropy_test(dat_h %>% filter(mr_keep == TRUE)))
  if (!is.null(pleio)) write_csv(pleio, file.path(path_dir, "pleiotropy_egger_intercept.csv"))

  # Leave-one-out
  loo <- NULL
  if (n_keep >= 3) {
    loo <- safe_call(TwoSampleMR::mr_leaveoneout(dat_h %>% filter(mr_keep == TRUE)))
    if (!is.null(loo)) write_csv(loo, file.path(path_dir, "leave_one_out.csv"))
  }

  # Single SNP
  ss <- NULL
  if (n_keep >= 2) {
    ss <- safe_call(TwoSampleMR::mr_singlesnp(dat_h %>% filter(mr_keep == TRUE)))
    if (!is.null(ss)) write_csv(ss, file.path(path_dir, "single_snp_results.csv"))
  }

  # MR-PRESSO
  presso <- run_presso(dat_h)
  presso_ok <- presso$ok
  if (presso_ok) {
    con <- file(file.path(path_dir, "mr_presso_results.txt"), open = "wt")
    writeLines(capture.output(print(presso$obj)), con)
    close(con)
  } else {
    writeLines(paste0("MR-PRESSO not run/failed: ", presso$msg),
               con = file.path(path_dir, "mr_presso_results.txt"))
  }

  # Plots
  scat <- safe_call(TwoSampleMR::mr_scatter_plot(TwoSampleMR::mr(dat_h %>% filter(mr_keep == TRUE)), dat_h %>% filter(mr_keep == TRUE)))
  if (!is.null(scat)) save_plot_list(scat, file.path(path_dir, "plots", "scatter_plot.png"))

  if (!is.null(ss)) {
    fp <- safe_call(TwoSampleMR::mr_forest_plot(ss))
    if (!is.null(fp)) save_plot_list(fp, file.path(path_dir, "plots", "snp_forest_plot.png"), height = 7.5)
    fun <- safe_call(TwoSampleMR::mr_funnel_plot(ss))
    if (!is.null(fun)) save_plot_list(fun, file.path(path_dir, "plots", "funnel_plot.png"))
  }

  if (!is.null(loo)) {
    lp <- safe_call(TwoSampleMR::mr_leaveoneout_plot(loo))
    if (!is.null(lp)) save_plot_list(lp, file.path(path_dir, "plots", "leave_one_out_plot.png"), height = 7.5)
  }

  # Extract pleiotropy p if available
  egger_int_p <- NA_real_
  if (!is.null(pleio) && nrow(pleio) > 0 && "pval" %in% colnames(pleio)) egger_int_p <- pleio$pval[1]

  tibble(
    exposure_name = exposure_name,
    outcome_name = outcome_name,
    outcome_id = outcome_id,
    path_label = path_label,
    n_snps_keep = n_keep,
    egger_intercept_p = egger_int_p,
    presso_ok = presso_ok,
    outdir = path_dir
  ) %>%
    left_join(
      mr_res_or %>% filter(method %in% c("Inverse variance weighted","MR Egger","Weighted median","Simple mode","Weighted mode","mr_ivw","mr_egger_regression","mr_weighted_median","mr_simple_mode","mr_weighted_mode")) %>%
        transmute(path_label, method, OR, pval),
      by = "path_label"
    )
}

# -----------------------------
# 5) Build MR job list from pathway CSVs
# -----------------------------
# Jobs include:
# A) Metabolic -> Inflammation (for MR validation of first edge)
# B) Inflammation -> CD8 (second edge)
# C) Inflammation -> CD8 (extra 3 paths)
jobs_A <- paths6 %>%
  distinct(metabolic, inflamm) %>%
  transmute(
    exposure_name = metabolic,
    outcome_name  = inflamm,
    exposure_id = get_id(metabolic),
    outcome_id  = ifelse(inflamm == "IL-10", IL10_DEFAULT, get_id(inflamm)),
    path_label = paste0(metabolic, " -> ", inflamm)
  )

jobs_B <- paths6 %>%
  distinct(inflamm, immune) %>%
  transmute(
    exposure_name = inflamm,
    outcome_name  = immune,
    exposure_id = ifelse(inflamm == "IL-10", IL10_DEFAULT, get_id(inflamm)),
    outcome_id  = get_id(immune),
    path_label = paste0(inflamm, " -> ", immune)
  )

jobs_C <- paths3 %>%
  distinct(inflamm, immune) %>%
  transmute(
    exposure_name = inflamm,
    outcome_name  = immune,
    exposure_id = ifelse(inflamm == "IL-10", IL10_DEFAULT, get_id(inflamm)),
    outcome_id  = get_id(immune),
    path_label = paste0(inflamm, " -> ", immune, " (extra)")
  )

jobs <- bind_rows(jobs_A, jobs_B, jobs_C) %>%
  distinct(exposure_name, outcome_name, exposure_id, outcome_id, path_label) %>%
  filter(!is.na(exposure_id), !is.na(outcome_id))

write_csv(jobs, file.path(OUTDIR, "mr_jobs_list.csv"))

# -----------------------------
# 6) Run all jobs + IL-10 switching
# -----------------------------
all_rows <- list()

for (i in seq_len(nrow(jobs))) {

  exn <- jobs$exposure_name[i]
  outn <- jobs$outcome_name[i]
  exid <- jobs$exposure_id[i]
  outid <- jobs$outcome_id[i]
  label <- jobs$path_label[i]

  # First run (default IL-10 if applicable)
  row1 <- run_one_path(exn, exid, outn, outid, label)
  if (is.null(row1)) next

  # If outcome is IL-10: check pleiotropy trigger and re-run with alternate IL-10 dataset
  used_il10 <- NA_character_
  switched  <- FALSE

  if (outn == "IL-10") {
    used_il10 <- outid
    egger_p <- row1$egger_intercept_p[1]

    if (!is.na(egger_p) && egger_p < PLEIO_TRIGGER_P) {
      message("  [IL-10 switch] Egger intercept p<0.05. Re-running with IL-10 alt dataset: ", IL10_ALT)
      row2 <- run_one_path(exn, exid, outn, IL10_ALT, paste0(label, " [IL10_ALT]"))
      if (!is.null(row2)) {
        switched <- TRUE
        used_il10 <- IL10_ALT
        # Keep both; but mark preferred as ALT
        row1 <- row1 %>% mutate(il10_dataset_used = outid, il10_switched = TRUE)
        row2 <- row2 %>% mutate(il10_dataset_used = IL10_ALT, il10_switched = TRUE, il10_preferred = TRUE)
        all_rows[[length(all_rows) + 1]] <- row1
        all_rows[[length(all_rows) + 1]] <- row2
        next
      }
    }
  }

  row1 <- row1 %>% mutate(
    il10_dataset_used = used_il10,
    il10_switched = switched,
    il10_preferred = ifelse(outn == "IL-10" & switched, FALSE, NA)
  )

  all_rows[[length(all_rows) + 1]] <- row1
}

# -----------------------------
# 7) Save overall summary
# -----------------------------
if (length(all_rows) > 0) {
  summary_df <- bind_rows(all_rows)
  write_csv(summary_df, file.path(OUTDIR, "summary_all_paths.csv"))
  message("\nSaved: ", file.path(OUTDIR, "summary_all_paths.csv"))
} else {
  message("\nNo paths completed.")
}

message("\nAll step11 outputs saved under: ", OUTDIR)
