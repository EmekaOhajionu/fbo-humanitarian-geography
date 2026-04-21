# =============================================================================
# faith_coding_nga_drc.R
# =============================================================================
# Full replication script for:
#
#   Ohajionu, C. (2026). Where Do Faith-Based Organizations Go?
#   Supply-Side Geographic Distribution of FBO Humanitarian Presence
#   in Nigeria Northeast and the Democratic Republic of Congo.
#   MA Report, University of Texas at Austin.
#
# Covers all three analytical stages:
#   1. Faith classification  (five-pass FORFA procedure)
#   2. Admin-unit aggregation and FBO share computation
#   3. OLS regression (H1 gap-filling, H3 co-religionist alignment)
#      and chi-square test (H2 sector specialisation)
#
# Input files
# -----------
#   nga_3w_master_geolocated.csv     Raw Nigeria 3W operational presence data
#   drc_3w_master_geolocated.csv     Raw DRC 3W operational presence data
#   nga_province_muslim_share.csv    State-level Muslim share (Nigeria DHS 2018)
#   drc_province_muslim_share.csv    Province-level Muslim share (DRC DHS 2023-24)
#
#   Muslim share CSV format (both files):
#     province,muslim_share
#     Adamawa,0.439
#     Borno,0.909
#     Yobe,0.989
#
# Output files (written to OUT_DIR)
# -----------------------------------
#   nga_3w_faith_coded_v2.csv        Full Nigeria dataset + faith_code + coding_confidence
#   drc_3w_faith_coded_v2.csv        Full DRC dataset    + faith_code + coding_confidence
#   nga_org_faithcodes_v2.csv        Org-level lookup table, Nigeria
#   drc_org_faithcodes_v2.csv        Org-level lookup table, DRC
#   nga_lga_summary.csv              LGA-level FBO share aggregation
#   drc_terr_summary.csv             Territoire-level FBO share aggregation
#   nga_ols_results.csv              Nigeria OLS table (M1-M4 + H1, HC3 SEs)
#   drc_ols_results.csv              DRC OLS table (M1-M3 + H1, HC3 SEs)
#   nga_chisq_sector.csv             Nigeria H2 contingency table
#   drc_chisq_sector.csv             DRC H2 contingency table
#
# Confirmed column names (from actual data)
# ------------------------------------------
#   Both datasets : organisation, org_type, cluster
#   Nigeria       : adm1_state (or adm1), adm2_lga (or adm2), cluster
#   DRC           : province, territoire, cluster
#   DRC org_type  : National NGO | International NGO | UN Agency |
#                   Government | Red Cross/Crescent | Other | Donor | NA
#
# Usage
# -----
#   Set the four PATH variables in Section 0, then:
#   source("faith_coding_nga_drc.R")
#   — or —
#   Rscript faith_coding_nga_drc.R
#
# Requirements
# ------------
#   install.packages(c("tidyverse", "sandwich", "lmtest", "broom"))
#
# Author : Chukwuemeka Ohajionu
# Project: Master's Report, University of Texas at Austin, 2025-2026
# Archive: https://github.com/yourusername/fbo-humanitarian-geography
# =============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(sandwich)   # HC3 robust variance-covariance matrix
  library(lmtest)     # coeftest() with robust SEs
  library(broom)      # tidy() model output
})


# =============================================================================
# SECTION 0: PATHS — edit these four lines
# =============================================================================

NGA_PATH        <- "nga_3w_master_geolocated.csv"
DRC_PATH        <- "drc_3w_master_geolocated.csv"
NGA_MUSLIM_PATH <- "nga_province_muslim_share.csv"   # columns: province, muslim_share
DRC_MUSLIM_PATH <- "drc_province_muslim_share.csv"   # columns: province, muslim_share
OUT_DIR         <- "./outputs"

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)


# =============================================================================
# SECTION 1: MANUAL OVERRIDE DICTIONARIES  (Pass 3)
# Keys  : lower-cased, trimmed organisation names or acronyms
# Values: "Christian" | "Muslim" | "Secular"
# =============================================================================

nga_manual <- tribble(
  ~org_key,                                                       ~faith_code,
  # ── CHRISTIAN ─────────────────────────────────────────────────
  "norwegian church aid",                                         "Christian",
  "nca",                                                          "Christian",
  "tearfund",                                                     "Christian",
  "zoa",                                                          "Christian",
  "zoa international",                                            "Christian",
  "malteser international",                                       "Christian",
  "caritas germany",                                              "Christian",
  "caritas nigeria",                                              "Christian",
  "catholic caritas foundation of nigeria",                       "Christian",
  "ccfn",                                                         "Christian",
  "catholic relief services",                                     "Christian",
  "crs",                                                          "Christian",
  "jesuit refugee service",                                       "Christian",
  "jrs",                                                          "Christian",
  "christian aid",                                                "Christian",
  "christian rural and urban development association of nigeria",  "Christian",
  "crudan",                                                       "Christian",
  "ekklesiyar yan'uwa a nigeria",                                 "Christian",
  "eyn",                                                          "Christian",
  "ecwa",                                                         "Christian",
  "samaritan care",                                               "Christian",
  "samaritan care foundation",                                    "Christian",
  "childvoice nigeria",                                           "Christian",
  "childvoice international nigeria",                             "Christian",
  "mary dinah foundation",                                        "Christian",
  "jireh doo foundation",                                         "Christian",
  "world vision nigeria",                                         "Christian",
  "wvi nigeria",                                                  "Christian",
  "lutheran world federation",                                    "Christian",
  "lwf",                                                          "Christian",
  "association of evangelicals in africa",                        "Christian",
  # ── MUSLIM ────────────────────────────────────────────────────
  "janna health foundation",                                      "Muslim",
  "albarka health spring foundation",                             "Muslim",
  "allamin foundation for peace and development",                 "Muslim",
  "kalthum foundation for peace",                                 "Muslim",
  "federation of muslim women associations in nigeria",           "Muslim",
  "fomwan",                                                       "Muslim",
  "islamic relief worldwide",                                     "Muslim",
  "islamic relief nigeria",                                       "Muslim",
  "irw",                                                          "Muslim",
  "aga khan foundation",                                          "Muslim",
  "akf",                                                          "Muslim",
  # ── SECULAR ───────────────────────────────────────────────────
  "goalprime organisation nigeria",                               "Secular",
  "gpon",                                                         "Secular",
  "neem foundation",                                              "Secular",
  "restoration of hope initiative",                               "Secular",
  "rohi",                                                         "Secular",
  "nigerian red cross society",                                   "Secular",
  "nrcs",                                                         "Secular",
  "mercy corps nigeria",                                          "Secular",
  "acted nigeria",                                                "Secular",
  "intersos nigeria",                                             "Secular",
  "plan international nigeria",                                   "Secular",
  "save the children nigeria",                                    "Secular",
  "international rescue committee",                               "Secular",
  "irc nigeria",                                                  "Secular",
  "norwegian refugee council",                                    "Secular",
  "nrc nigeria",                                                  "Secular",
  "oxfam nigeria",                                                "Secular",
  "action against hunger nigeria",                                "Secular",
  "acf nigeria",                                                  "Secular",
  "concern worldwide nigeria",                                    "Secular",
  "international medical corps nigeria",                          "Secular",
  "samuel hall",                                                  "Secular",
  "ground truth solutions",                                       "Secular",
  "reach",                                                        "Secular",
  "reach initiative",                                             "Secular",
  "impact initiatives",                                           "Secular"
)

drc_manual <- tribble(
  ~org_key,                                                           ~faith_code,
  # ── CHRISTIAN ─────────────────────────────────────────────────────
  "medair",                                                           "Christian",
  "samaritan's purse",                                                "Christian",
  "samaritans purse",                                                 "Christian",
  "avsi",                                                             "Christian",
  "associazione volontari per il servizio internationale",            "Christian",
  "bureau ecuménique d'appui au développement",                       "Christian",
  "bureau oecuménique d'appui au développement",                      "Christian",
  "bead",                                                             "Christian",
  "centre oeucuménique pour la promotion du monde rural",             "Christian",
  "heal africa",                                                      "Christian",
  "heal afrique",                                                     "Christian",
  "mcc",                                                              "Christian",
  "mennonite central committee",                                      "Christian",
  "caritas développement congo",                                      "Christian",
  "caritas developpement congo",                                      "Christian",
  "cadev",                                                            "Christian",
  "cdc caritas",                                                      "Christian",
  "église du christ au congo",                                        "Christian",
  "eglise du christ au congo",                                        "Christian",
  "ecc",                                                              "Christian",
  "kimbanguist community",                                            "Christian",
  "cepac",                                                            "Christian",
  "cbca",                                                             "Christian",
  "convention baptiste du congo",                                     "Christian",
  "world vision drc",                                                 "Christian",
  "world vision rdc",                                                 "Christian",
  "wvi rdc",                                                          "Christian",
  "adra",                                                             "Christian",
  "adra drc",                                                         "Christian",
  "crs drc",                                                          "Christian",
  "catholic relief services drc",                                     "Christian",
  "tearfund drc",                                                     "Christian",
  "zoa drc",                                                          "Christian",
  "lutheran world federation drc",                                    "Christian",
  "lwf drc",                                                          "Christian",
  "norwegian church aid drc",                                         "Christian",
  "nca drc",                                                          "Christian",
  "jrs drc",                                                          "Christian",
  # ── MUSLIM ────────────────────────────────────────────────────────
  "secours islamique france",                                         "Muslim",
  "sif",                                                              "Muslim",
  "aga khan foundation drc",                                          "Muslim",
  "akf drc",                                                          "Muslim",
  "zakat foundation",                                                 "Muslim",
  "muslim aid",                                                       "Muslim",
  "islamic relief worldwide drc",                                     "Muslim",
  # ── SECULAR ───────────────────────────────────────────────────────
  "sarcaf",                                                           "Secular",
  "lofepaco",                                                         "Secular",
  "programme alimentaire mondial",                                    "Secular",
  "pam",                                                              "Secular",
  "organisation internationale pour les migrations",                  "Secular",
  "oim",                                                              "Secular",
  "alliance for international medical action",                        "Secular",
  "alima",                                                            "Secular",
  "people in need",                                                   "Secular",
  "pin",                                                              "Secular",
  "solidarités international",                                        "Secular",
  "premiere urgence internationale",                                  "Secular",
  "pui",                                                              "Secular",
  "msf belgique",                                                     "Secular",
  "msf france",                                                       "Secular",
  "msf ocg",                                                          "Secular",
  "msf oca",                                                          "Secular",
  "msf hollande",                                                     "Secular",
  "icrc",                                                             "Secular",
  "cicr",                                                             "Secular",
  "croix rouge de la rdc",                                            "Secular",
  "croix rouge du congo",                                             "Secular",
  "immap",                                                            "Secular"
)


# =============================================================================
# SECTION 2: KEYWORD PATTERNS  (Pass 4)
# Applied via str_detect() with regex() to lower-cased, trimmed org names.
# =============================================================================

christian_kw <- paste(c(
  "\\bchrist", "\\bcatholic", "\\bcatholique\\b", "\\bcaritas\\b",
  "\\bjesuit\\b", "\\beglise\\b", "\u00e9glise\\b", "\\bpentecot",
  "\\bevangel", "\u00e9vangel", "\\bbaptist", "\\badventist",
  "\\bmennonite\\b", "\\bdiocese\\b", "dioc\u00e8se\\b",
  "arm\u00e9e du salut", "armee du salut", "\\bmission\\b",
  "\\bcepac\\b", "\\bwvi\\b", "world vision", "\\becumeni",
  "\u00e9cum\u00e9ni", "oeucum\u00e9ni", "\\bkimbanguist",
  "\\bekklesiyar\\b", "\\bekklisiyar\\b", "\\bekelisiyar\\b",
  "\\bjireh\\b", "\\bmalteser\\b", "\\btearfund\\b",
  "norwegian church", "\\bjrs\\b", "\\bzoa\\b", "\\bblindenmission\\b",
  "\\bcbca\\b", "\\blutheran\\b", "luth\u00e9rien", "\\bparoisse\\b",
  "\\banglican\\b", "\\bdioces\\b"
), collapse = "|")

muslim_kw <- paste(c(
  "\\bmuslim\\b", "\\bislam", "\\bmusulman", "\\bislamique\\b",
  "\\baga khan\\b", "\\bzakat\\b", "\\bjami\\b", "\\bmadrasa\\b",
  "secours islamique", "islamic relief"
), collapse = "|")

secular_kw <- paste(c(
  "united nations", "nations unies", "\\bwfp\\b", "\\bpam\\b",
  "programme alimentaire", "\\bfao\\b", "\\bwho\\b", "\\boms\\b",
  "\\bunicef\\b", "\\bunhcr\\b", "\\bhcr\\b", "\\bundp\\b",
  "\\bpnud\\b", "\\bunfpa\\b", "\\bfnuap\\b", "\\biom\\b",
  "\\boim\\b", "\\bunops\\b", "\\bocha\\b",
  "\\bmsf\\b", "m\u00e9decins sans", "medecins sans",
  "\\bintersos\\b", "\\bcoopi\\b", "\\bacted\\b", "\\boxfam\\b",
  "action contre la faim", "\\bacf\\b",
  "solidarit\u00e9s", "solidarites", "premi\u00e8re urgence",
  "\\bgiz\\b", "mercy corps", "plan international",
  "save the children", "\\birc\\b", "\\bnrc\\b",
  "\\balima\\b", "people in need", "\\bimmap\\b", "\\bneem\\b",
  "goalprime", "goal prime", "restoration of hope", "\\brohi\\b",
  "\\bministry\\b", "minist\u00e8re", "ministere", "gouvernement",
  "\\bgovernment\\b", "state agency", "\\bphcda\\b", "\\bphcmb\\b",
  "\\bsphcda\\b", "zone de sant\u00e9", "zone sante",
  "hospital management", "national commission", "national population",
  "national agency", "victims support fund", "education board",
  "agriculture development programme",
  "\\blofepaco\\b", "\\bsarcaf\\b",
  "\\bicrc\\b", "\\bcicr\\b", "croix rouge", "red cross", "red crescent"
), collapse = "|")


# =============================================================================
# SECTION 3: DRC CLUSTER STANDARDISATION
# Maps 57 French variant spellings to 8 canonical English labels.
# Rows mapped to "EXCLUDE" are dropped before the H2 chi-square test.
# =============================================================================

drc_cluster_map <- c(
  # Protection
  "protection"                                          = "Protection",
  "protection générale"                                 = "Protection",
  "protection: protection générale"                     = "Protection",
  "protection de l`enfance"                             = "Protection",
  "protection: protection de l'enfant"                  = "Protection",
  "protection - violences basées sur le genre"          = "Protection",
  "protection: violences basées sur le genre"           = "Protection",
  "protection: logement, terre et propriété"            = "Protection",
  "protection - logement, terre et propriété"           = "Protection",
  "protection: lutte anti-mines"                        = "Protection",
  "droits humains"                                      = "Protection",
  "genre"                                               = "Protection",
  # Food Security
  "sécurité alimentaire"                                = "Food Security",
  "sare (sécurité alimentaire et relance économique)"   = "Food Security",
  # Health
  "santé"                                               = "Health",
  "cluster sante"                                       = "Health",
  # WASH
  "eau, assainissement et hygiène"                      = "WASH",
  "eau, hygiène et assainissement"                      = "WASH",
  "eau hygiene assenissement"                           = "WASH",
  "eau"                                                 = "WASH",
  "wash"                                                = "WASH",
  "assainissement"                                      = "WASH",
  "hygiène & changement de comportement"                = "WASH",
  "cwg/gttm"                                            = "WASH",
  # Nutrition
  "nutrition"                                           = "Nutrition",
  # Education
  "education"                                           = "Education",
  "cluster education"                                   = "Education",
  # Shelter & NFI
  "abris/ame"                                           = "Shelter & NFI",
  "abris/ami"                                           = "Shelter & NFI",
  "abris et non vivres"                                 = "Shelter & NFI",
  "abris"                                               = "Shelter & NFI",
  "abri"                                                = "Shelter & NFI",
  "ame"                                                 = "Shelter & NFI",
  "ame et abris"                                        = "Shelter & NFI",
  "groupe de travail article ménager essentiel"         = "Shelter & NFI",
  # Early Recovery
  "relèvement précoce"                                  = "Early Recovery",
  # CCCM
  "coordination et gestion des camps"                   = "CCCM",
  "cccm"                                                = "CCCM",
  "administration et gestion des sites"                 = "CCCM",
  # Multisectoral — excluded from H2
  "multisectoriel"                                      = "EXCLUDE",
  "multi-sectoriel"                                     = "EXCLUDE",
  "multi-setoriel"                                      = "EXCLUDE",
  "ms"                                                  = "EXCLUDE",
  "cash multi-sectoriel"                                = "EXCLUDE",
  "cash"                                                = "EXCLUDE",
  "eha, secal"                                          = "EXCLUDE",
  "nutrition / santé / wash"                            = "EXCLUDE",
  "santé, nutrition, wash"                              = "EXCLUDE",
  "santé, wash"                                         = "EXCLUDE",
  "sante et protection"                                 = "EXCLUDE",
  "sante/nutrition /wash /protection"                   = "EXCLUDE",
  # Coordination/logistics — excluded from H2
  "log"                                                 = "EXCLUDE",
  "gc"                                                  = "EXCLUDE",
  "gouvernance"                                         = "EXCLUDE",
  "finances"                                            = "EXCLUDE",
  "de"                                                  = "EXCLUDE"
)

std_drc_cluster <- function(x) {
  key <- tolower(trimws(x))
  mapped <- drc_cluster_map[key]
  ifelse(is.na(mapped), x, mapped)
}


# =============================================================================
# SECTION 4: CLASSIFICATION FUNCTION  (five-pass FORFA procedure)
# =============================================================================

classify_org <- function(org_name, org_type, manual_dict) {
  n <- tolower(trimws(org_name))
  t <- tolower(trimws(ifelse(is.na(org_type), "", org_type)))

  # Pass 1: org_type = Government
  if (str_detect(t, "government")) return(c("Secular", "High"))

  # Pass 2: org_type = UN Agency or Red Cross/Crescent
  if (str_detect(t, "un agency|red cross|red crescent")) return(c("Secular", "High"))

  # Pass 3: Manual dictionary lookup
  match <- filter(manual_dict, org_key == n)
  if (nrow(match) > 0) return(c(match$faith_code[1], "High"))

  # Pass 4: Keyword matching (Christian → Muslim → Secular)
  if (str_detect(n, regex(christian_kw, ignore_case = TRUE))) return(c("Christian", "Medium"))
  if (str_detect(n, regex(muslim_kw,   ignore_case = TRUE))) return(c("Muslim",    "Medium"))
  if (str_detect(n, regex(secular_kw,  ignore_case = TRUE))) return(c("Secular",   "Medium"))

  # Pass 5: Residual
  return(c("Ambiguous", "Low"))
}

code_dataset <- function(df, manual_dict) {
  result <- map2(
    df$organisation,
    df$org_type,
    ~ classify_org(.x, .y, manual_dict)
  )
  df %>%
    mutate(
      faith_code        = map_chr(result, 1),
      coding_confidence = map_chr(result, 2),
      is_fbo            = as.integer(faith_code %in% c("Christian", "Muslim"))
    )
}


# =============================================================================
# SECTION 5: FBO SHARE AGGREGATION
# =============================================================================

fbo_share <- function(df, unit_col) {
  # Deduplicate to unique org × unit
  deduped <- df %>%
    select(organisation, all_of(unit_col), faith_code) %>%
    distinct(organisation, .data[[unit_col]], .keep_all = TRUE)

  # Full counts (for inclusive spec and log_total_orgs)
  full_cts <- deduped %>%
    group_by(.data[[unit_col]]) %>%
    summarise(
      n_total_raw = n(),
      n_ambiguous = sum(faith_code == "Ambiguous"),
      .groups = "drop"
    )

  # Conservative: exclude Ambiguous from denominator
  summary <- deduped %>%
    filter(faith_code != "Ambiguous") %>%
    group_by(.data[[unit_col]]) %>%
    summarise(
      n_orgs_classified = n(),
      n_christian = sum(faith_code == "Christian"),
      n_muslim    = sum(faith_code == "Muslim"),
      n_fbo       = sum(faith_code %in% c("Christian", "Muslim")),
      n_secular   = sum(faith_code == "Secular"),
      .groups = "drop"
    ) %>%
    left_join(full_cts, by = unit_col) %>%
    mutate(
      fbo_share_conservative = n_fbo / n_orgs_classified,
      fbo_share_inclusive    = n_fbo / n_total_raw,
      log_total_orgs         = log(n_total_raw + 1)
    )

  return(summary)
}


# =============================================================================
# SECTION 6: OLS WITH HC3 ROBUST STANDARD ERRORS
# =============================================================================

# Helper: extract tidy coefficient table with HC3 robust SEs
robust_tbl <- function(model, label) {
  ct <- coeftest(model, vcov = vcovHC(model, type = "HC3"))
  tidy(ct) %>%
    mutate(
      model         = label,
      r_squared     = summary(model)$r.squared,
      adj_r_squared = summary(model)$adj.r.squared,
      n             = nobs(model)
    ) %>%
    select(model, term, estimate, std.error, statistic, p.value,
           r_squared, adj_r_squared, n)
}

run_ols_nigeria <- function(nga_lga, nga_raw, muslim_df) {
  message("\n--- Nigeria OLS ---")

  # Detect column names
  state_col  <- names(nga_raw)[str_detect(tolower(names(nga_raw)), "adm1|state")][1]
  lga_col    <- names(nga_raw)[str_detect(tolower(names(nga_raw)), "adm2|lga")][1]
  sector_col <- names(nga_raw)[str_detect(tolower(names(nga_raw)), "cluster")][1]

  # LGA → state crosswalk
  lga_state <- nga_raw %>%
    select(lga = all_of(lga_col), state = all_of(state_col)) %>%
    distinct()

  # Sector breadth per LGA
  sector_bw <- nga_raw %>%
    group_by(lga = .data[[lga_col]]) %>%
    summarise(sector_breadth = n_distinct(.data[[sector_col]]), .groups = "drop")

  # Rename unit column to "lga"
  unit_col <- names(nga_lga)[1]
  reg <- nga_lga %>%
    rename(lga = all_of(unit_col)) %>%
    left_join(lga_state, by = "lga") %>%
    left_join(muslim_df %>% rename(state = province), by = "state") %>%
    left_join(sector_bw, by = "lga") %>%
    filter(!is.na(fbo_share_conservative), !is.na(muslim_share))

  message("  Sample: ", nrow(reg), " LGAs")

  m1  <- lm(fbo_share_conservative ~ muslim_share,                                      data = reg)
  m2  <- lm(fbo_share_conservative ~ muslim_share + log_total_orgs,                     data = reg)
  m3  <- lm(fbo_share_conservative ~ muslim_share + log_total_orgs + sector_breadth,    data = reg)
  m4  <- lm(fbo_share_conservative ~ muslim_share + log_total_orgs + factor(state),     data = reg)
  mh1 <- lm(fbo_share_conservative ~ log_total_orgs,                                    data = reg)

  for (nm in c("m1","m2","m3","m4","mh1")) {
    m <- get(nm)
    message(sprintf("  %s: R²=%.3f", nm, summary(m)$r.squared))
    print(coeftest(m, vcov = vcovHC(m, "HC3")))
  }

  bind_rows(
    robust_tbl(m1,  "M1_bivariate"),
    robust_tbl(m2,  "M2_org_density"),
    robust_tbl(m3,  "M3_sector_breadth"),
    robust_tbl(m4,  "M4_state_fe"),
    robust_tbl(mh1, "H1_standalone")
  )
}


run_ols_drc <- function(drc_terr, drc_raw, muslim_df, min_orgs = 5) {
  message("\n--- DRC OLS ---")
  # NOTE: M4 (province fixed effects) is omitted.
  # muslim_share is assigned at province level, so including province FEs
  # creates a rank-deficient design matrix (no within-province variation).

  terr_col   <- names(drc_raw)[str_detect(tolower(names(drc_raw)), "^territoire$")][1]
  prov_col   <- names(drc_raw)[str_detect(tolower(names(drc_raw)), "^province$")][1]
  sector_col <- names(drc_raw)[str_detect(tolower(names(drc_raw)), "^cluster$")][1]

  terr_prov <- drc_raw %>%
    select(territoire = all_of(terr_col), province = all_of(prov_col)) %>%
    distinct()

  sector_bw <- drc_raw %>%
    group_by(territoire = .data[[terr_col]]) %>%
    summarise(sector_breadth = n_distinct(.data[[sector_col]]), .groups = "drop")

  unit_col <- names(drc_terr)[1]
  reg <- drc_terr %>%
    rename(territoire = all_of(unit_col)) %>%
    left_join(terr_prov, by = "territoire") %>%
    left_join(muslim_df, by = "province") %>%
    left_join(sector_bw, by = "territoire") %>%
    filter(!is.na(fbo_share_conservative), !is.na(muslim_share),
           n_total_raw >= min_orgs)

  message("  Sample: ", nrow(reg), " territoires (>=", min_orgs, " org floor)")

  m1  <- lm(fbo_share_conservative ~ muslim_share,                                   data = reg)
  m2  <- lm(fbo_share_conservative ~ muslim_share + log_total_orgs,                  data = reg)
  m3  <- lm(fbo_share_conservative ~ muslim_share + log_total_orgs + sector_breadth, data = reg)
  mh1 <- lm(fbo_share_conservative ~ log_total_orgs,                                 data = reg)

  for (nm in c("m1","m2","m3","mh1")) {
    m <- get(nm)
    message(sprintf("  %s: R²=%.3f", nm, summary(m)$r.squared))
    print(coeftest(m, vcov = vcovHC(m, "HC3")))
  }

  bind_rows(
    robust_tbl(m1,  "M1_bivariate"),
    robust_tbl(m2,  "M2_org_density"),
    robust_tbl(m3,  "M3_sector_breadth"),
    robust_tbl(mh1, "H1_standalone")
  )
}


# =============================================================================
# SECTION 7: CHI-SQUARE TEST  (H2: Sector Specialisation)
# =============================================================================

run_chisq <- function(df_coded, country, cluster_col, std_map = NULL) {
  sub <- df_coded %>%
    filter(faith_code %in% c("Christian", "Muslim", "Secular")) %>%
    mutate(org_broad = if_else(faith_code %in% c("Christian", "Muslim"), "FBO", "NFBO"))

  # Apply cluster standardisation for DRC
  if (!is.null(std_map)) {
    sub <- sub %>%
      mutate(!!cluster_col := map_chr(.data[[cluster_col]],
                                      ~ {k <- tolower(trimws(.x))
                                         ifelse(k %in% names(std_map), std_map[k], .x)}))
    sub <- filter(sub, .data[[cluster_col]] != "EXCLUDE")
  }

  sub <- sub %>% filter(!is.na(.data[[cluster_col]]))

  ct <- table(sub$org_broad, sub[[cluster_col]])
  test <- chisq.test(ct)
  message(sprintf("\n  %s H2 — chi2=%.1f, df=%d, p=%.4f",
                  country, test$statistic, test$parameter, test$p.value))
  message("  Row proportions (%):")
  print(round(prop.table(ct, margin = 1) * 100, 1))

  as.data.frame.matrix(ct)
}


# =============================================================================
# SECTION 8: MAIN EXECUTION
# =============================================================================

message(rep("=", 60))
message(" Ohajionu (2026) — R Replication Script")
message(rep("=", 60))

# Load Muslim share inputs
nga_muslim <- read_csv(NGA_MUSLIM_PATH, show_col_types = FALSE)
drc_muslim <- read_csv(DRC_MUSLIM_PATH, show_col_types = FALSE)
stopifnot("province" %in% names(nga_muslim), "muslim_share" %in% names(nga_muslim))
stopifnot("province" %in% names(drc_muslim), "muslim_share" %in% names(drc_muslim))


# ── NIGERIA ──────────────────────────────────────────────────────────────────
message("\n[Nigeria]")
nga_raw <- read_csv(NGA_PATH, show_col_types = FALSE)
message("  ", nrow(nga_raw), " rows | ", n_distinct(nga_raw$organisation), " unique orgs")

nga_coded <- code_dataset(nga_raw, nga_manual)
write_csv(nga_coded, file.path(OUT_DIR, "nga_3w_faith_coded_v2.csv"))
message("  Saved: nga_3w_faith_coded_v2.csv")

# Org-level lookup — one row per org, highest-confidence code wins
conf_order <- c("High" = 0, "Medium" = 1, "Low" = 2)
nga_orgs <- nga_coded %>%
  mutate(.conf_rank = conf_order[coding_confidence]) %>%
  arrange(.conf_rank) %>%
  distinct(organisation, .keep_all = TRUE) %>%
  select(organisation, org_type, faith_code, coding_confidence) %>%
  arrange(organisation)
write_csv(nga_orgs, file.path(OUT_DIR, "nga_org_faithcodes_v2.csv"))
message("  Saved: nga_org_faithcodes_v2.csv")

# Classification summary
message("\n  Classification (unique orgs):")
nga_coded %>%
  distinct(organisation, .keep_all = TRUE) %>%
  count(faith_code) %>%
  mutate(pct = round(100 * n / sum(n), 1)) %>%
  print()

# LGA aggregation
lga_col <- names(nga_raw)[str_detect(tolower(names(nga_raw)), "adm2|lga")][1]
nga_lga <- fbo_share(nga_coded, unit_col = lga_col)
write_csv(nga_lga, file.path(OUT_DIR, "nga_lga_summary.csv"))
message("  Saved: nga_lga_summary.csv (", nrow(nga_lga), " LGAs)")

# H2 chi-square
cluster_col_nga <- names(nga_raw)[str_detect(tolower(names(nga_raw)), "cluster")][1]
nga_ct <- run_chisq(nga_coded, "Nigeria", cluster_col = cluster_col_nga)
write_csv(nga_ct %>% rownames_to_column("org_type"), file.path(OUT_DIR, "nga_chisq_sector.csv"))
message("  Saved: nga_chisq_sector.csv")

# OLS
nga_ols <- run_ols_nigeria(nga_lga, nga_raw, nga_muslim)
write_csv(nga_ols, file.path(OUT_DIR, "nga_ols_results.csv"))
message("  Saved: nga_ols_results.csv")


# ── DRC ───────────────────────────────────────────────────────────────────────
message("\n[DRC]")
drc_raw <- read_csv(DRC_PATH, show_col_types = FALSE)
pre <- nrow(drc_raw)
drc_raw <- drc_raw %>% filter(tolower(trimws(organisation)) != "autre")
message("  ", pre, " rows | ", pre - nrow(drc_raw), " 'Autre' removed | ",
        nrow(drc_raw), " retained | ", n_distinct(drc_raw$organisation), " unique orgs")

drc_coded <- code_dataset(drc_raw, drc_manual)
write_csv(drc_coded, file.path(OUT_DIR, "drc_3w_faith_coded_v2.csv"))
message("  Saved: drc_3w_faith_coded_v2.csv")

drc_orgs <- drc_coded %>%
  mutate(.conf_rank = conf_order[coding_confidence]) %>%
  arrange(.conf_rank) %>%
  distinct(organisation, .keep_all = TRUE) %>%
  select(organisation, org_type, faith_code, coding_confidence) %>%
  arrange(organisation)
write_csv(drc_orgs, file.path(OUT_DIR, "drc_org_faithcodes_v2.csv"))
message("  Saved: drc_org_faithcodes_v2.csv")

message("\n  Classification (unique orgs):")
drc_coded %>%
  distinct(organisation, .keep_all = TRUE) %>%
  count(faith_code) %>%
  mutate(pct = round(100 * n / sum(n), 1)) %>%
  print()

terr_col <- names(drc_raw)[str_detect(tolower(names(drc_raw)), "^territoire$")][1]
drc_terr <- fbo_share(drc_coded, unit_col = terr_col)
write_csv(drc_terr, file.path(OUT_DIR, "drc_terr_summary.csv"))
message("  Saved: drc_terr_summary.csv (", nrow(drc_terr), " territoires)")

# H2 chi-square — standardise cluster column first
drc_coded_std <- drc_coded %>%
  mutate(cluster_std = std_drc_cluster(cluster))
drc_ct <- run_chisq(drc_coded_std, "DRC",
                    cluster_col = "cluster_std",
                    std_map = drc_cluster_map)
write_csv(drc_ct %>% rownames_to_column("org_type"), file.path(OUT_DIR, "drc_chisq_sector.csv"))
message("  Saved: drc_chisq_sector.csv")

# OLS
drc_ols <- run_ols_drc(drc_terr, drc_raw, drc_muslim)
write_csv(drc_ols, file.path(OUT_DIR, "drc_ols_results.csv"))
message("  Saved: drc_ols_results.csv")

message("\n", rep("=", 60))
message("Done. All outputs in: ", OUT_DIR)
message(rep("=", 60))
