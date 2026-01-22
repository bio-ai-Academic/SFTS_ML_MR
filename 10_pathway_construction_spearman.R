# ============================================================
# 10_pathway_construction_spearman.R
# Pathway construction strategy: correlation -> causal validation
# - Spearman correlations among Boruta-selected key variables
# - Filter pairs: |r| > 0.3 and P < 0.05
# - Build 3-node candidate paths: Metabolic -> Inflammation -> Immune (CD8)
# - Also build Inflammation -> Immune (CD8) MR paths
#
# Outputs:
# 1) spearman_pairs_all.csv              (all pairwise r & p)
# 2) spearman_pairs_filtered.csv         (|r|>0.3 & p<0.05)
# 3) candidate_triads_met_infl_immune.csv (all triads meeting both edges)
# 4) selected_6_paths_for_mr.csv         (your 6 paths)
# 5) selected_infl_to_cd8_paths.csv      (IL-6/8/10 -> CD8)
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(tidyr)
})

# -----------------------------
# 0) Input
# -----------------------------
DATA_PATH <- "SFTS_clinical_data.csv"   # TODO: change
TARGET_COL <- "outcome"                # optional (not used here)

# Paste your 15 Boruta features here (must match column names in CSV)
BORUTA15 <- c(
  # TODO: replace with your 15 features, e.g.
  # "IL-6", "TNF-α", "PLR", "AST", "ALB", "eGFR", ...
)

# Domains for triad construction (use EXACT column names)
METABOLIC <- c("AST", "eGFR", "GLU")
INFLAMM   <- c("IL-6", "IL-8", "IL-10")
IMMUNE    <- c("CD8")

# Correlation filter rule (as in your manuscript)
R_TH <- 0.3
P_TH <- 0.05

# Option A: Auto-select top 6 triads by |r_met_infl| + |r_infl_immune|
AUTO_SELECT_TOP6 <- FALSE

# Option B: Force your manuscript 6 paths (recommended for consistency)
FORCE_MANUSCRIPT_6 <- TRUE

MANUSCRIPT_6 <- tibble::tribble(
  ~metabolic, ~inflamm, ~immune,
  "AST",      "IL-6",   "CD8",
  "AST",      "IL-10",  "CD8",
  "AST",      "IL-8",   "CD8",
  "GLU",      "IL-10",  "CD8",
  "eGFR",     "IL-10",  "CD8",
  "eGFR",     "IL-8",   "CD8"
)

INFL_TO_CD8_3 <- tibble::tribble(
  ~inflamm, ~immune,
  "IL-6",   "CD8",
  "IL-8",   "CD8",
  "IL-10",  "CD8"
)

# -----------------------------
# 1) Load data and subset to Boruta15
# -----------------------------
if (!file.exists(DATA_PATH)) stop("Cannot find data file: ", DATA_PATH)
df <- read_csv(DATA_PATH, show_col_types = FALSE)

if (length(BORUTA15) == 0) stop("BORUTA15 is empty. Paste your 15 feature names.")

missing_cols <- setdiff(BORUTA15, colnames(df))
if (length(missing_cols) > 0) stop("These BORUTA15 columns are missing in data: ", paste(missing_cols, collapse = ", "))

X <- df %>% select(all_of(BORUTA15))

# Ensure numeric (Spearman needs numeric vectors)
# Convert factors/characters to numeric if possible; otherwise error.
for (nm in colnames(X)) {
  if (is.character(X[[nm]]) || is.factor(X[[nm]])) {
    suppressWarnings({
      X[[nm]] <- as.numeric(as.character(X[[nm]]))
    })
  }
  if (!is.numeric(X[[nm]])) {
    stop("Column is not numeric after coercion: ", nm)
  }
}

# -----------------------------
# 2) Pairwise Spearman: r and p
# -----------------------------
vars <- colnames(X)
pairs <- expand.grid(var1 = vars, var2 = vars, stringsAsFactors = FALSE) %>%
  filter(var1 < var2)

spearman_one <- function(a, b) {
  ct <- suppressWarnings(cor.test(a, b, method = "spearman", exact = FALSE))
  c(r = unname(ct$estimate), p = ct$p.value)
}

res_list <- lapply(seq_len(nrow(pairs)), function(i) {
  v1 <- pairs$var1[i]; v2 <- pairs$var2[i]
  out <- spearman_one(X[[v1]], X[[v2]])
  tibble(var1 = v1, var2 = v2, r = out["r"], p = out["p"])
})

pairs_all <- bind_rows(res_list) %>%
  mutate(
    abs_r = abs(r),
    sig = (abs_r > R_TH & p < P_TH)
  ) %>%
  arrange(desc(abs_r), p)

write_csv(pairs_all, "spearman_pairs_all.csv")

pairs_filt <- pairs_all %>% filter(sig)
write_csv(pairs_filt, "spearman_pairs_filtered.csv")

# -----------------------------
# 3) Build triads: Metabolic -> Inflammation -> Immune (CD8)
#    Condition:
#    - Metabolic--Inflamm significant
#    - Inflamm--CD8 significant
# -----------------------------
# helper to get r/p for an unordered pair
get_pair_stats <- function(v1, v2, pairs_table) {
  a <- min(v1, v2); b <- max(v1, v2)
  row <- pairs_table %>% filter(var1 == a, var2 == b)
  if (nrow(row) == 0) return(tibble(r = NA_real_, p = NA_real_))
  row %>% select(r, p)
}

met_infl_edges <- expand.grid(metabolic = METABOLIC, inflamm = INFLAMM, stringsAsFactors = FALSE) %>%
  rowwise() %>%
  mutate(tmp = list(get_pair_stats(metabolic, inflamm, pairs_all))) %>%
  tidyr::unnest(tmp) %>%
  ungroup() %>%
  mutate(abs_r = abs(r), sig = (abs_r > R_TH & p < P_TH))

infl_imm_edges <- expand.grid(inflamm = INFLAMM, immune = IMMUNE, stringsAsFactors = FALSE) %>%
  rowwise() %>%
  mutate(tmp = list(get_pair_stats(inflamm, immune, pairs_all))) %>%
  tidyr::unnest(tmp) %>%
  ungroup() %>%
  mutate(abs_r = abs(r), sig = (abs_r > R_TH & p < P_TH))

# all candidate triads that meet both edges
candidate_triads <- met_infl_edges %>%
  filter(sig) %>%
  select(metabolic, inflamm, r_met_infl = r, p_met_infl = p, abs_r_met_infl = abs_r) %>%
  inner_join(
    infl_imm_edges %>%
      filter(sig) %>%
      select(inflamm, immune, r_infl_imm = r, p_infl_imm = p, abs_r_infl_imm = abs_r),
    by = "inflamm"
  ) %>%
  mutate(
    score = abs_r_met_infl + abs_r_infl_imm
  ) %>%
  arrange(desc(score), p_met_infl, p_infl_imm)

write_csv(candidate_triads, "candidate_triads_met_infl_immune.csv")

# -----------------------------
# 4) Select 6 triads for MR
# -----------------------------
selected6 <- NULL

if (FORCE_MANUSCRIPT_6) {
  selected6 <- MANUSCRIPT_6 %>%
    rowwise() %>%
    mutate(
      tmp1 = list(get_pair_stats(metabolic, inflamm, pairs_all)),
      tmp2 = list(get_pair_stats(inflamm, immune, pairs_all))
    ) %>%
    tidyr::unnest(tmp1) %>%
    rename(r_met_infl = r, p_met_infl = p) %>%
    tidyr::unnest(tmp2) %>%
    rename(r_infl_imm = r, p_infl_imm = p) %>%
    ungroup() %>%
    mutate(
      abs_r_met_infl = abs(r_met_infl),
      abs_r_infl_imm = abs(r_infl_imm),
      pass_rule = (abs_r_met_infl > R_TH & p_met_infl < P_TH & abs_r_infl_imm > R_TH & p_infl_imm < P_TH)
    )
} else if (AUTO_SELECT_TOP6) {
  selected6 <- candidate_triads %>%
    select(metabolic, inflamm, immune, r_met_infl, p_met_infl, r_infl_imm, p_infl_imm, score) %>%
    head(6) %>%
    mutate(pass_rule = TRUE)
} else {
  # default: take top 6 from candidates (if available)
  selected6 <- candidate_triads %>%
    select(metabolic, inflamm, immune, r_met_infl, p_met_infl, r_infl_imm, p_infl_imm, score) %>%
    head(6) %>%
    mutate(pass_rule = TRUE)
}

write_csv(selected6, "selected_6_paths_for_mr.csv")

# -----------------------------
# 5) Inflammation -> CD8 paths for MR
# -----------------------------
infl_to_cd8 <- INFL_TO_CD8_3 %>%
  rowwise() %>%
  mutate(tmp = list(get_pair_stats(inflamm, immune, pairs_all))) %>%
  tidyr::unnest(tmp) %>%
  rename(r_infl_imm = r, p_infl_imm = p) %>%
  ungroup() %>%
  mutate(abs_r = abs(r_infl_imm), pass_rule = (abs_r > R_TH & p_infl_imm < P_TH))

write_csv(infl_to_cd8, "selected_infl_to_cd8_paths.csv")

# -----------------------------
# 6) Console summary
# -----------------------------
message("Saved:")
message(" - spearman_pairs_all.csv")
message(" - spearman_pairs_filtered.csv (|r|>0.3 & p<0.05)")
message(" - candidate_triads_met_infl_immune.csv")
message(" - selected_6_paths_for_mr.csv")
message(" - selected_infl_to_cd8_paths.csv")

if (FORCE_MANUSCRIPT_6) {
  message("\nNote: FORCE_MANUSCRIPT_6=TRUE; pass_rule indicates whether each manuscript path meets |r|>0.3 & p<0.05 on BOTH edges in this dataset.")
}
