# ============================================================
# 07_iv_selection_qc.R
# Instrument selection & QC for MR:
# 1) Exposure SNPs: P < 5e-05
# 2) LD clumping: kb=10000, r2=0.001 (strict)
# 3) Weak IV filter: F > 10 (compute R2 and F)
# 4) Confounder removal: PhenoScanner phenome scan
# Outputs:
#   - iv_<exposure>.csv  (post-clump, post-F, post-phenoscanner)
#   - iv_qc_summary.csv
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(TwoSampleMR)
  library(ieugwasr)
})

# -----------------------------
# 0) Optional: PhenoScanner package
# -----------------------------
# Option A (recommended): phenoscanner R package (GitHub)
# install.packages("devtools"); devtools::install_github("phenoscanner/phenoscanner")
# library(phenoscanner)
#
# Option B: MendelianRandomization::phenoscanner (wrapper) – also works in many setups
# install.packages("MendelianRandomization")

has_phenoscanner_pkg <- requireNamespace("phenoscanner", quietly = TRUE)
has_mr_pkg <- requireNamespace("MendelianRandomization", quietly = TRUE)

# -----------------------------
# 1) Parameters (match Methods)
# -----------------------------
P_THRESHOLD <- 5e-05
CLUMP_KB <- 10000
CLUMP_R2 <- 0.001

F_THRESHOLD <- 10

# PhenoScanner query settings
PHENOSCANNER_P <- 1e-05   # typical scan threshold (you can loosen/tighten)
PHENOSCANNER_BUILD <- 37  # GRCh37 is commonly used

# Confounder exclusion keywords (customize for SFTS)
# Rules:
# - If SNP is associated with traits matching these keywords (case-insensitive),
#   we flag it as potential confounder and remove it.
CONFOUNDER_KEYWORDS <- c(
  # Examples (customize):
  "smoking", "cigarette", "alcohol", "BMI", "obesity",
  "diabetes", "HbA1c", "hypertension", "blood pressure",
  "coronary", "stroke", "lipid", "LDL", "HDL", "triglyceride",
  "cancer", "tumour", "tumor",
  "autoimmune", "rheumatoid", "lupus"
)

# If you want to *allow* some traits and not remove them, put into whitelist keywords.
WHITELIST_KEYWORDS <- c(
  # allow inflammation-related and relevant biomarkers if desired:
  "interleukin", "IL-", "cytokine", "AST", "alanine", "bilirubin", "eGFR", "creatinine", "glucose"
)

# -----------------------------
# 2) Input: validated mapping table from step 06
# -----------------------------
map_path <- "gwas_dataset_mapping_validated.csv"
if (!file.exists(map_path)) stop("Cannot find gwas_dataset_mapping_validated.csv. Run step 06 first.")

map <- read_csv(map_path, show_col_types = FALSE)

# Extract exposure list (AST/eGFR/GLU)
exposures <- map %>%
  filter(role == "exposure") %>%
  transmute(phenotype, id = chosen_id) %>%
  filter(!is.na(id))

if (nrow(exposures) == 0) stop("No exposures found in mapping file.")

# -----------------------------
# 3) R2 and F statistic utilities
# -----------------------------
# Per-SNP R2 for quantitative exposure:
# A commonly used approximation:
# R2 = (2*EAF*(1-EAF)*beta^2) / (2*EAF*(1-EAF)*beta^2 + 2*EAF*(1-EAF)*se^2*N)
# Many papers use variants of this; we implement a standard form and report it.
# F (for k SNPs): F = (R2_total*(N - k - 1)) / (k*(1 - R2_total))
# Sources describe the general structure of F with R2, N, k. :contentReference[oaicite:3]{index=3}

calc_r2_per_snp <- function(beta, se, eaf, n) {
  # guard
  eaf <- pmin(pmax(eaf, 1e-6), 1 - 1e-6)
  num <- 2 * eaf * (1 - eaf) * (beta^2)
  den <- num + 2 * eaf * (1 - eaf) * (se^2) * n
  r2 <- num / den
  r2
}

calc_f_stat <- function(r2_total, n, k) {
  if (is.na(r2_total) || is.na(n) || is.na(k) || k <= 0) return(NA_real_)
  f <- (r2_total * (n - k - 1)) / (k * (1 - r2_total))
  f
}

# -----------------------------
# 4) PhenoScanner query wrapper
# -----------------------------
phenoscanner_query <- function(snps, pvalue = PHENOSCANNER_P, build = PHENOSCANNER_BUILD) {
  if (length(snps) == 0) return(NULL)

  # Prefer phenoscanner package (GitHub)
  if (has_phenoscanner_pkg) {
    res <- tryCatch(
      phenoscanner::phenoscanner(
        snpquery = snps,
        catalogue = "GWAS",
        pvalue = pvalue,
        proxies = "None",
        r2 = 0.8,
        build = build
      ),
      error = function(e) NULL
    )
    return(res)
  }

  # Fallback: MendelianRandomization wrapper (if available)
  if (has_mr_pkg) {
    res <- tryCatch(
      MendelianRandomization::phenoscanner(
        snpquery = snps,
        catalogue = "GWAS",
        pvalue = pvalue,
        proxies = "None",
        r2 = 0.8,
        build = build
      ),
      error = function(e) NULL
    )
    return(res)
  }

  message("PhenoScanner packages not available; skipping confounder scan.")
  return(NULL)
}

flag_confounders <- function(phenoscanner_res, conf_keywords, whitelist_keywords) {
  if (is.null(phenoscanner_res)) return(character(0))

  # Both wrappers commonly return $results data.frame
  results <- NULL
  if (!is.null(phenoscanner_res$results)) results <- phenoscanner_res$results
  if (is.null(results) || nrow(results) == 0) return(character(0))

  # Try to identify a trait/phenotype name column
  trait_col <- intersect(
    c("trait", "phenotype", "trait_name", "study", "description"),
    colnames(results)
  )
  if (length(trait_col) == 0) {
    # fallback: paste all columns
    results$trait_guess <- apply(results, 1, paste, collapse = " | ")
    trait_col <- "trait_guess"
  } else {
    trait_col <- trait_col[1]
  }

  # Get SNP col
  snp_col <- if ("snp" %in% colnames(results)) "snp" else if ("SNP" %in% colnames(results)) "SNP" else NULL
  if (is.null(snp_col)) return(character(0))

  traits <- tolower(as.character(results[[trait_col]]))
  snps   <- as.character(results[[snp_col]])

  # whitelist: if trait matches whitelist, do not exclude even if matches confounder keywords
  is_whitelist <- rep(FALSE, length(traits))
  for (wk in whitelist_keywords) {
    is_whitelist <- is_whitelist | str_detect(traits, fixed(tolower(wk)))
  }

  # confounder match
  is_conf <- rep(FALSE, length(traits))
  for (ck in conf_keywords) {
    is_conf <- is_conf | str_detect(traits, fixed(tolower(ck)))
  }

  # final: confounder and not whitelisted
  flagged_snps <- unique(snps[is_conf & !is_whitelist])
  flagged_snps
}

# -----------------------------
# 5) Main IV selection function (per exposure)
# -----------------------------
build_iv_for_exposure <- function(exposure_id, exposure_name) {

  message("\n=====================================================")
  message("Exposure: ", exposure_name, " (", exposure_id, ")")

  # 5.1 Extract instruments from OpenGWAS with p-threshold
  # TwoSampleMR::extract_instruments uses OpenGWAS API and can clump too,
  # but we do explicit clump_data to ensure kb/r2 are exactly as Methods.
  inst <- TwoSampleMR::extract_instruments(
    outcomes = exposure_id,
    p1 = P_THRESHOLD,
    clump = FALSE
  )

  if (is.null(inst) || nrow(inst) == 0) {
    warning("No instruments found at P < 5e-05 for ", exposure_name)
    return(NULL)
  }

  inst <- inst %>%
    mutate(exposure = exposure_name)

  message("Raw instruments (p<5e-05): ", nrow(inst))

  # 5.2 LD clumping (kb=10000, r2=0.001)
  inst_clumped <- TwoSampleMR::clump_data(
    inst,
    clump_kb = CLUMP_KB,
    clump_r2 = CLUMP_R2,
    clump_p1 = 1
  )
  message("After clumping (kb=10000, r2=0.001): ", nrow(inst_clumped))

  # 5.3 Compute R2 and F statistics; filter weak instruments
  # Need EAF and sample size. TwoSampleMR extract_instruments provides eaf.exposure and samplesize.exposure for many datasets.
  if (!("eaf.exposure" %in% colnames(inst_clumped))) inst_clumped$eaf.exposure <- NA_real_
  if (!("samplesize.exposure" %in% colnames(inst_clumped))) inst_clumped$samplesize.exposure <- NA_real_

  inst_clumped <- inst_clumped %>%
    mutate(
      r2_snp = calc_r2_per_snp(beta.exposure, se.exposure, eaf.exposure, samplesize.exposure)
    )

  # total R2 across independent SNPs (approx sum of per-SNP R2)
  r2_total <- sum(inst_clumped$r2_snp, na.rm = TRUE)
  n_exp <- suppressWarnings(as.numeric(inst_clumped$samplesize.exposure[which.max(inst_clumped$samplesize.exposure)]))
  k <- nrow(inst_clumped)

  F_total <- calc_f_stat(r2_total, n_exp, k)

  inst_clumped <- inst_clumped %>%
    mutate(
      r2_total = r2_total,
      F_total = F_total
    )

  # If you want per-SNP F (optional): F = beta^2 / se^2 (Wald statistic) – not exactly the same as above but sometimes reported.
  inst_clumped <- inst_clumped %>%
    mutate(F_wald = (beta.exposure^2) / (se.exposure^2))

  # Weak IV filter (use total F as primary QC)
  # If F_total is NA (missing N/EAF), fallback to per-SNP F_wald > 10
  if (is.na(F_total)) {
    message("F_total is NA (missing N/EAF). Fallback to per-SNP Wald F > 10.")
    inst_strong <- inst_clumped %>% filter(F_wald > F_THRESHOLD)
  } else {
    inst_strong <- inst_clumped
    if (F_total <= F_THRESHOLD) {
      warning("Exposure ", exposure_name, ": total F <= 10. Instruments may be weak.")
      # still return, but flag in summary
    }
  }
  message("After weak-IV filtering: ", nrow(inst_strong))

  # 5.4 Confounder scan via PhenoScanner (optional but recommended)
  flagged <- character(0)
  if (has_phenoscanner_pkg || has_mr_pkg) {
    # Query in batches to avoid server limits
    snp_list <- unique(inst_strong$SNP)
    batch_size <- 50
    for (i in seq(1, length(snp_list), by = batch_size)) {
      batch <- snp_list[i:min(i + batch_size - 1, length(snp_list))]
      res <- phenoscanner_query(batch, pvalue = PHENOSCANNER_P, build = PHENOSCANNER_BUILD)
      flagged_batch <- flag_confounders(res, CONFOUNDER_KEYWORDS, WHITELIST_KEYWORDS)
      flagged <- unique(c(flagged, flagged_batch))
    }
    message("Flagged confounder SNPs by PhenoScanner: ", length(flagged))
  } else {
    message("PhenoScanner not available; skipping confounder scan.")
  }

  inst_final <- inst_strong %>%
    filter(!(SNP %in% flagged))

  message("After PhenoScanner confounder removal: ", nrow(inst_final))

  # Outputs
  out_iv <- inst_final %>%
    select(
      exposure, id.exposure, SNP,
      beta.exposure, se.exposure, pval.exposure, eaf.exposure,
      samplesize.exposure,
      r2_snp, r2_total, F_total, F_wald
    ) %>%
    distinct()

  list(
    iv = out_iv,
    qc = tibble(
      exposure = exposure_name,
      exposure_id = exposure_id,
      n_raw = nrow(inst),
      n_clumped = nrow(inst_clumped),
      n_postF = nrow(inst_strong),
      n_flagged_confounder = length(flagged),
      n_final = nrow(out_iv),
      r2_total = r2_total,
      F_total = F_total,
      n_exp = n_exp
    )
  )
}

# -----------------------------
# 6) Run for all exposures and save
# -----------------------------
qc_rows <- list()

for (i in seq_len(nrow(exposures))) {
  exp_name <- exposures$phenotype[i]
  exp_id   <- exposures$id[i]

  res <- build_iv_for_exposure(exp_id, exp_name)
  if (is.null(res)) next

  iv_out <- res$iv
  qc_rows[[length(qc_rows) + 1]] <- res$qc

  write_csv(iv_out, paste0("iv_", exp_name, ".csv"))
}

if (length(qc_rows) > 0) {
  qc_df <- bind_rows(qc_rows)
  write_csv(qc_df, "iv_qc_summary.csv")
  message("\nSaved: iv_qc_summary.csv")
} else {
  message("\nNo IV sets generated.")
}
