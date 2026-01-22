# ============================================================
# 08_mr_main_analysis_multimethods_presso.R
# Main MR analysis (multi-method estimation) + MR-PRESSO
# Methods:
# - IVW
# - MR-Egger
# - Weighted median
# - Simple mode
# - Weighted mode
# + MR-PRESSO for outliers / pleiotropy-robust estimation
#
# Inputs:
# - gwas_dataset_mapping_validated.csv
# - iv_<EXPOSURE>.csv (from step 07)
#
# Outputs (per path):
# - results/<path>/mr_multimethod_results.csv
# - results/<path>/harmonised_data.csv
# - results/<path>/mr_presso_results.txt
# - results_all_paths_mr_multimethod.csv
# - results_all_paths_mr_presso_summary.csv
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(TwoSampleMR)
  library(MRPRESSO)
})

# -----------------------------
# 0) Global parameters
# -----------------------------
MAP_PATH <- "gwas_dataset_mapping_validated.csv"

# You can keep IL-10 default = prot-a-1464, and switch to ebi-a-GCST004444 only for specific paths later.
IL10_DEFAULT <- "prot-a-1464"
IL10_ALT     <- "ebi-a-GCST004444"

# MR methods to run (TwoSampleMR method names)
MR_METHODS <- c(
  "mr_ivw",
  "mr_egger_regression",
  "mr_weighted_median",
  "mr_simple_mode",
  "mr_weighted_mode"
)

# MR-PRESSO settings
PRESSO_NB_DISTR <- 1000    # you can use 10000 for publication-grade, but 1000 is ok for dev
PRESSO_SIG      <- 0.05

# Output folder
OUTDIR <- "mr_results_step08"
dir.create(OUTDIR, showWarnings = FALSE)

# -----------------------------
# 1) Load mapping
# -----------------------------
if (!file.exists(MAP_PATH)) stop("Cannot find gwas_dataset_mapping_validated.csv (run step 06).")
map <- read_csv(MAP_PATH, show_col_types = FALSE)

# Helper: get GWAS id by phenotype key (e.g. IL-6, IL-8, CD8)
get_id <- function(phenotype_key) {
  id <- map %>%
    filter(phenotype == phenotype_key) %>%
    pull(chosen_id) %>%
    unique()
  id <- id[!is.na(id)]
  if (length(id) == 0) return(NA_character_)
  id[1]
}

ID_IL6 <- get_id("IL-6")
ID_IL8 <- get_id("IL-8")
ID_CD8 <- get_id("CD8")

# IL-10: keep both options
ID_IL10_DEFAULT <- IL10_DEFAULT
ID_IL10_ALT     <- IL10_ALT

# -----------------------------
# 2) Define MR paths to run
# -----------------------------
# These are exactly the 6 "metabolic -> inflammatory" paths in your manuscript.
# (You can extend later for IL-6/8/10 -> CD8 in step 09/10.)
mr_paths <- tibble::tribble(
  ~exposure, ~iv_file,         ~outcome, ~outcome_id,         ~note,
  "AST",     "iv_AST.csv",     "IL-6",   ID_IL6,              "AST -> IL-6",
  "AST",     "iv_AST.csv",     "IL-8",   ID_IL8,              "AST -> IL-8",
  "AST",     "iv_AST.csv",     "IL-10",  ID_IL10_DEFAULT,     "AST -> IL-10 (default dataset)",
  "GLU",     "iv_GLU.csv",     "IL-10",  ID_IL10_DEFAULT,     "GLU -> IL-10 (default dataset)",
  "eGFR",    "iv_eGFR.csv",    "IL-8",   ID_IL8,              "eGFR -> IL-8",
  "eGFR",    "iv_eGFR.csv",    "IL-10",  ID_IL10_DEFAULT,     "eGFR -> IL-10 (default dataset)"
) %>%
  mutate(
    outcome_id = ifelse(is.na(outcome_id) | outcome_id == "", NA_character_, outcome_id)
  )

# Safety check
if (any(is.na(mr_paths$outcome_id))) {
  warning("Some outcome_id are NA. Please check mapping file (step 06) and IL-10 IDs.")
}

# -----------------------------
# 3) Utilities
# -----------------------------
safe_extract_outcome <- function(snps, outcome_id) {
  tryCatch(
    TwoSampleMR::extract_outcome_data(snps = snps, outcomes = outcome_id),
    error = function(e) NULL
  )
}

safe_harmonise <- function(exp_dat, out_dat) {
  tryCatch(
    TwoSampleMR::harmonise_data(exposure_dat = exp_dat, outcome_dat = out_dat, action = 2),
    error = function(e) NULL
  )
}

format_or_ci <- function(or, lci, uci) {
  sprintf("%.3f (%.3f–%.3f)", or, lci, uci)
}

mr_to_or <- function(mr_res) {
  # Convert beta -> OR (since you reported OR in manuscript)
  mr_res %>%
    mutate(
      OR = exp(b),
      OR_lci95 = exp(b - 1.96 * se),
      OR_uci95 = exp(b + 1.96 * se),
      OR_CI = format_or_ci(OR, OR_lci95, OR_uci95)
    )
}

run_mr_multimethod <- function(dat_h) {
  TwoSampleMR::mr(dat_h, method_list = MR_METHODS)
}

run_mr_presso <- function(dat_h) {
  # MR-PRESSO requires at least 4 instruments typically.
  # Also needs columns: BetaOutcome, BetaExposure, SdOutcome, SdExposure
  dat2 <- dat_h %>%
    filter(mr_keep == TRUE) %>%
    filter(!is.na(beta.exposure), !is.na(beta.outcome), !is.na(se.exposure), !is.na(se.outcome))

  if (nrow(dat2) < 4) return(list(ok = FALSE, msg = "Not enough SNPs for MR-PRESSO (<4).", presso = NULL))

  presso <- tryCatch(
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

  if (inherits(presso, "error")) {
    return(list(ok = FALSE, msg = paste0("MR-PRESSO error: ", presso$message), presso = NULL))
  }

  list(ok = TRUE, msg = "OK", presso = presso)
}

save_presso_text <- function(presso_obj, out_file) {
  con <- file(out_file, open = "wt")
  on.exit(close(con), add = TRUE)
  writeLines(capture.output(print(presso_obj)), con = con)
}

# -----------------------------
# 4) Main loop over paths
# -----------------------------
all_mr_rows <- list()
all_presso_rows <- list()

for (i in seq_len(nrow(mr_paths))) {

  exp_name <- mr_paths$exposure[i]
  iv_file  <- mr_paths$iv_file[i]
  out_name <- mr_paths$outcome[i]
  out_id   <- mr_paths$outcome_id[i]
  note     <- mr_paths$note[i]

  message("\n=====================================================")
  message("Running: ", note)
  message("Exposure IV file: ", iv_file)
  message("Outcome GWAS ID:  ", out_id)

  if (!file.exists(iv_file)) {
    warning("Missing IV file: ", iv_file, " (run step 07). Skipping.")
    next
  }
  if (is.na(out_id) || out_id == "") {
    warning("Outcome ID missing for ", note, ". Skipping.")
    next
  }

  # Create output directory per path
  path_tag <- paste0(exp_name, "_to_", gsub("[^A-Za-z0-9]+", "_", out_name), "_", out_id)
  path_dir <- file.path(OUTDIR, path_tag)
  dir.create(path_dir, showWarnings = FALSE, recursive = TRUE)

  # 4.1 Load exposure instruments
  exp_dat <- read_csv(iv_file, show_col_types = FALSE)

  # TwoSampleMR expects specific column names; we map them.
  # Required columns: SNP, beta.exposure, se.exposure, effect_allele.exposure, other_allele.exposure, eaf.exposure, pval.exposure
  # Your iv_*.csv currently contains beta.exposure/se.exposure/pval.exposure/eaf.exposure but not alleles;
  # Therefore we re-extract the exposure SNPs via OpenGWAS to get allele info consistently.
  # This is the safest MR practice.

  exposure_id <- exp_dat$id.exposure[1]
  snps <- unique(exp_dat$SNP)

  exp_full <- tryCatch(
    TwoSampleMR::extract_instruments(outcomes = exposure_id, p1 = P_THRESHOLD, clump = FALSE),
    error = function(e) NULL
  )
  if (is.null(exp_full) || nrow(exp_full) == 0) {
    warning("Failed to re-extract exposure instruments from OpenGWAS for: ", exposure_id)
    next
  }
  exp_full <- exp_full %>% filter(SNP %in% snps)

  # 4.2 Extract outcome data
  out_dat <- safe_extract_outcome(snps = exp_full$SNP, outcome_id = out_id)
  if (is.null(out_dat) || nrow(out_dat) == 0) {
    warning("No outcome data returned for: ", note)
    next
  }

  # 4.3 Harmonise
  dat_h <- safe_harmonise(exp_full, out_dat)
  if (is.null(dat_h) || nrow(dat_h) == 0) {
    warning("Harmonisation failed for: ", note)
    next
  }

  # Save harmonised dataset
  write_csv(dat_h, file.path(path_dir, "harmonised_data.csv"))

  # Count instruments kept
  n_total <- nrow(dat_h)
  n_keep  <- sum(dat_h$mr_keep, na.rm = TRUE)

  # 4.4 MR multi-method
  mr_res <- run_mr_multimethod(dat_h)
  mr_res_or <- mr_to_or(mr_res) %>%
    mutate(
      exposure_name = exp_name,
      outcome_name = out_name,
      outcome_id = out_id,
      note = note,
      n_snps_total = n_total,
      n_snps_keep = n_keep
    ) %>%
    select(exposure_name, outcome_name, outcome_id, note,
           method, nsnp, b, se, pval, OR, OR_lci95, OR_uci95, OR_CI,
           n_snps_total, n_snps_keep)

  write_csv(mr_res_or, file.path(path_dir, "mr_multimethod_results.csv"))

  all_mr_rows[[length(all_mr_rows) + 1]] <- mr_res_or

  # 4.5 MR-PRESSO
  presso_res <- run_mr_presso(dat_h)
  presso_summary <- tibble(
    exposure_name = exp_name,
    outcome_name = out_name,
    outcome_id = out_id,
    note = note,
    n_snps_keep = n_keep,
    presso_ok = presso_res$ok,
    presso_msg = presso_res$msg
  )

  if (presso_res$ok) {
    save_presso_text(presso_res$presso, file.path(path_dir, "mr_presso_results.txt"))
    # Try to extract the main causal estimate if present
    # Structure can vary by version; we keep text output as primary record.
    presso_summary$presso_saved <- TRUE
  } else {
    presso_summary$presso_saved <- FALSE
  }

  write_csv(presso_summary, file.path(path_dir, "mr_presso_summary.csv"))
  all_presso_rows[[length(all_presso_rows) + 1]] <- presso_summary
}

# -----------------------------
# 5) Save combined results
# -----------------------------
if (length(all_mr_rows) > 0) {
  all_mr <- bind_rows(all_mr_rows)
  write_csv(all_mr, file.path(OUTDIR, "results_all_paths_mr_multimethod.csv"))
  message("\nSaved: results_all_paths_mr_multimethod.csv")
} else {
  message("\nNo MR results generated.")
}

if (length(all_presso_rows) > 0) {
  all_presso <- bind_rows(all_presso_rows)
  write_csv(all_presso, file.path(OUTDIR, "results_all_paths_mr_presso_summary.csv"))
  message("Saved: results_all_paths_mr_presso_summary.csv")
}

message("\nAll outputs saved under: ", OUTDIR)
message("Next step: heterogeneity + pleiotropy + leave-one-out + plots (Figure 4/5/S5–S10).")
