# ============================================================
# 06_gwas_dataset_mapping.R
# Public GWAS resource integration & phenotype-to-dataset mapping
# - Data source: IEU OpenGWAS / OpenGWAS API
# - Validate dataset IDs (existence + basic metadata)
# - Support IL-10 dataset switching (based on pleiotropy decision)
# - Provide CD8 dataset discovery by keyword search
# Outputs:
#   1) gwas_dataset_mapping.csv
#   2) gwas_dataset_mapping_validated.csv
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(stringr)
  library(ieugwasr)
})

# -----------------------------
# 0) Optional: configure token
# -----------------------------
# If you have an OpenGWAS JWT token, set it here.
# Sys.setenv(OPENGWAS_JWT = "YOUR_TOKEN")
# ieugwasr::set_opengwas_jwt(Sys.getenv("OPENGWAS_JWT"))

# -----------------------------
# 1) User-defined phenotype list
# -----------------------------
# NOTE:
# - You wrote IL-6 = prot-a-1538, but OpenGWAS page shows IL-6 = prot-a-1539.
#   We'll keep your reported ID as primary and add a fallback.
# - AST bbj-a-8 is commonly used in MR papers, but the webpage may be JS-loaded.
#   We'll still keep it and attempt metadata query via API (works in many cases).

phenotypes <- tibble::tribble(
  ~domain,     ~phenotype, ~role,       ~id_primary,           ~id_fallback,          ~note,
  "Metabolic", "AST",      "exposure",   "bbj-a-8",             "ebi-a-GCST005064",    "AST dataset; BBJ ID often cited; fallback is AST levels",
  "Metabolic", "eGFR",     "exposure",   "ieu-a-1284",          NA_character_,         "Estimated glomerular filtration rate (eGFR)",
  "Metabolic", "GLU",      "exposure",   "met-d-Glucose",       NA_character_,         "Glucose (metabolites GWAS; confirm by API)",
  "Inflamm",   "IL-6",     "outcome",    "prot-a-1538",         "prot-a-1539",         "OpenGWAS page indicates IL-6 as prot-a-1539",
  "Inflamm",   "IL-8",     "outcome",    "prot-a-749",          NA_character_,         "Interleukin-8",
  "Inflamm",   "IL-10_A",  "outcome",    "prot-a-1464",         NA_character_,         "IL-10 dataset A (proteomics)",
  "Inflamm",   "IL-10_B",  "outcome",    "ebi-a-GCST004444",    NA_character_,         "IL-10 levels (used when pleiotropy is problematic)",
  "Immune",    "CD8",      "outcome",    NA_character_,         NA_character_,         "Immune cell trait; will be searched by keyword"
)

# -----------------------------
# 2) Helper: safely query gwasinfo
# -----------------------------
safe_gwasinfo <- function(id) {
  if (is.na(id) || id == "") return(NULL)
  out <- tryCatch(
    ieugwasr::gwasinfo(id),
    error = function(e) NULL
  )
  out
}

# -----------------------------
# 3) Validate primary/fallback IDs by API metadata
# -----------------------------
validate_one <- function(id_primary, id_fallback) {
  meta1 <- safe_gwasinfo(id_primary)
  if (!is.null(meta1)) {
    return(list(chosen_id = id_primary, meta = meta1, used_fallback = FALSE))
  }
  meta2 <- safe_gwasinfo(id_fallback)
  if (!is.null(meta2)) {
    return(list(chosen_id = id_fallback, meta = meta2, used_fallback = TRUE))
  }
  return(list(chosen_id = NA_character_, meta = NULL, used_fallback = NA))
}

validated <- phenotypes %>%
  mutate(row_id = row_number()) %>%
  rowwise() %>%
  mutate(tmp = list(validate_one(id_primary, id_fallback))) %>%
  ungroup() %>%
  mutate(
    chosen_id     = vapply(tmp, function(x) x$chosen_id, character(1)),
    used_fallback = vapply(tmp, function(x) x$used_fallback, logical(1)),
    meta          = lapply(tmp, function(x) x$meta)
  ) %>%
  select(-tmp)

# extract key metadata fields (if available)
meta_to_row <- function(meta) {
  if (is.null(meta)) {
    return(tibble(
      trait = NA_character_,
      sample_size = NA_real_,
      population = NA_character_,
      build = NA_character_,
      category = NA_character_,
      subcategory = NA_character_,
      author = NA_character_
    ))
  }
  tibble(
    trait       = meta$trait %||% NA_character_,
    sample_size = suppressWarnings(as.numeric(meta$sample_size %||% NA_real_)),
    population  = meta$population %||% NA_character_,
    build       = meta$build %||% NA_character_,
    category    = meta$category %||% NA_character_,
    subcategory = meta$subcategory %||% NA_character_,
    author      = meta$author %||% NA_character_
  )
}

`%||%` <- function(a, b) if (!is.null(a) && length(a) > 0) a else b

validated_meta <- validated %>%
  mutate(meta_row = lapply(meta, meta_to_row)) %>%
  tidyr::unnest(meta_row) %>%
  select(-meta)

# -----------------------------
# 4) CD8 dataset discovery by keyword
# -----------------------------
# Because CD8 immune traits have multiple encodings (absolute count, ratio, CD8 on marker subsets),
# we provide a reproducible search step. You can pick one final ID and lock it in.
# Example keyword: "CD8" / "CD8+ T cell" / "CD8 T cell absolute count" etc.

search_cd8_keyword <- function(keyword = "CD8") {
  res <- tryCatch(
    ieugwasr::gwasinfo(keyword),
    error = function(e) NULL
  )
  # If keyword query doesn't work in your environment, you can use ieugwasr::gwasinfo("ebi-a-GCST90002118") directly.
  res
}

# Try a robust approach: use a known CD8-related ID found in OpenGWAS pages (example)
cd8_candidate_id <- "ebi-a-GCST90002118"  # example CD8-related immune phenotype
cd8_meta <- safe_gwasinfo(cd8_candidate_id)

cd8_row <- tibble(
  domain      = "Immune",
  phenotype   = "CD8",
  role        = "outcome",
  id_primary  = cd8_candidate_id,
  id_fallback = NA_character_,
  note        = "Example CD8 immune phenotype; replace with your final chosen CD8 GWAS ID if different",
  row_id      = max(validated_meta$row_id) + 1
) %>%
  mutate(
    chosen_id     = if (!is.null(cd8_meta)) cd8_candidate_id else NA_character_,
    used_fallback = FALSE
  ) %>%
  mutate(meta_row = list(meta_to_row(cd8_meta))) %>%
  tidyr::unnest(meta_row)

# -----------------------------
# 5) IL-10 dataset switching logic
# -----------------------------
# In your paper: most IL-10 MR uses prot-a-1464, but when pleiotropy is detected, switch to ebi-a-GCST004444.
# Here we output BOTH and let downstream MR script choose:
#   - IL-10 default = IL-10_A (prot-a-1464)
#   - IL-10 alternative = IL-10_B (ebi-a-GCST004444)

final_map <- bind_rows(
  validated_meta %>% filter(phenotype != "CD8"),
  cd8_row
) %>%
  arrange(domain, phenotype)

# -----------------------------
# 6) Save outputs
# -----------------------------
write_csv(phenotypes, "gwas_dataset_mapping.csv")
write_csv(final_map, "gwas_dataset_mapping_validated.csv")

message("Saved: gwas_dataset_mapping.csv")
message("Saved: gwas_dataset_mapping_validated.csv")
message("\nCheck IL-6 mapping: if prot-a-1538 is invalid, script will auto-switch to prot-a-1539.")
message("Check CD8 mapping: replace cd8_candidate_id with the final immune trait ID you used in the manuscript if needed.")
