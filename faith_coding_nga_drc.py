"""
faith_coding_nga_drc.py
=======================
Full replication script for:

  Ohajionu, C. (2026). Where Do Faith-Based Organizations Go?
  Supply-Side Geographic Distribution of FBO Humanitarian Presence
  in Nigeria Northeast and the Democratic Republic of Congo.
  MA Report, University of Texas at Austin.

Covers all three analytical stages:
  1. Faith classification  (five-pass FORFA procedure)
  2. Admin-unit aggregation and FBO share computation
  3. OLS regression (H1 gap-filling, H3 co-religionist alignment)
     and chi-square test (H2 sector specialisation)

Input files
-----------
  nga_3w_master_geolocated.csv     Raw Nigeria 3W operational presence data
  drc_3w_master_geolocated.csv     Raw DRC 3W operational presence data
  nga_province_muslim_share.csv    State-level Muslim share (Nigeria DHS 2018)
  drc_province_muslim_share.csv    Province-level Muslim share (DRC DHS 2023-24)

  Muslim share CSV format (both files):
      province,muslim_share
      Adamawa,0.439
      Borno,0.909
      Yobe,0.989

Output files (written to --outdir)
-----------------------------------
  nga_3w_faith_coded_v2.csv        Full Nigeria dataset + faith_code + coding_confidence
  drc_3w_faith_coded_v2.csv        Full DRC dataset    + faith_code + coding_confidence
  nga_org_faithcodes_v2.csv        Org-level lookup table, Nigeria (402 unique orgs)
  drc_org_faithcodes_v2.csv        Org-level lookup table, DRC   (3,395 unique orgs)
  nga_lga_summary.csv              LGA-level FBO share aggregation
  drc_terr_summary.csv             Territoire-level FBO share aggregation
  nga_ols_results.csv              Nigeria OLS table (M1-M4 + H1, HC3 SEs)
  drc_ols_results.csv              DRC OLS table (M1-M3 + H1, HC3 SEs)
  nga_chisq_sector.csv             Nigeria H2 contingency table
  drc_chisq_sector.csv             DRC H2 contingency table (cluster-standardised)

Confirmed column names (from actual data)
------------------------------------------
  Both datasets : organisation, org_type, cluster
  Nigeria       : adm1_state (or adm1), adm2_lga (or adm2), cluster
  DRC           : province, territoire, cluster
  DRC org_type values: National NGO | International NGO | UN Agency |
                        Government | Red Cross/Crescent | Other | Donor

Usage
-----
  python faith_coding_nga_drc.py \\
      --nga  nga_3w_master_geolocated.csv \\
      --drc  drc_3w_master_geolocated.csv \\
      --nga_muslim  nga_province_muslim_share.csv \\
      --drc_muslim  drc_province_muslim_share.csv \\
      --outdir ./outputs

Requirements
------------
  pip install pandas numpy scipy statsmodels

Author : Chukwuemeka Ohajionu
Project: Master's Report, University of Texas at Austin, 2025-2026
Archive: https://github.com/yourusername/fbo-humanitarian-geography
"""

import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import statsmodels.formula.api as smf
from statsmodels.stats.sandwich_covariance import cov_hc3


# =============================================================================
# 0.  CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="FORFA faith classification + OLS replication for NGA/DRC 3W data"
    )
    p.add_argument("--nga",        required=True)
    p.add_argument("--drc",        required=True)
    p.add_argument("--nga_muslim", required=True,
                   help="CSV with columns [province, muslim_share] — state level, Nigeria DHS 2018")
    p.add_argument("--drc_muslim", required=True,
                   help="CSV with columns [province, muslim_share] — province level, DRC DHS 2023-24")
    p.add_argument("--outdir",     default="./outputs")
    return p.parse_args()


# =============================================================================
# 1.  KEYWORD LISTS  (Pass 4)
#     Applied via re.search() to lower-cased, stripped org names.
#     Order of checking: Christian → Muslim → Secular.
# =============================================================================

CHRISTIAN_KW = [
    r"\bchrist",           # Christ, Christian, Christoffel
    r"\bcatholic",
    r"\bcatholique\b",     # French
    r"\bcaritas\b",        # Always Catholic-affiliated
    r"\bjesuit\b",
    r"\beglise\b",         # French: église
    r"\b\u00e9glise\b",
    r"\bpentecot",
    r"\bevangel",
    r"\b\u00e9vangel",     # Évangélique
    r"\bbaptist",
    r"\badventist",
    r"\bmennonite\b",
    r"\bdiocese\b",
    r"\bdioc\u00e8se\b",   # Diocèse
    r"\barm\u00e9e du salut\b",
    r"\barmee du salut\b",
    r"\bmission\b",        # Strong Christian signal in DRC
    r"\bcepac\b",
    r"\bwvi\b",
    r"\bworld vision\b",
    r"\becumeni",
    r"\b\u00e9cum\u00e9ni",
    r"\boeucum\u00e9ni",
    r"\bkimbanguist",
    r"\bekklesiyar\b",     # Church of the Brethren in Hausa
    r"\bekklisiyar\b",
    r"\bekelisiyar\b",
    r"\bjireh\b",          # Hebrew name for God
    r"\bmalteser\b",
    r"\btearfund\b",
    r"\bnorwegian church\b",
    r"\bjrs\b",
    r"\bzoa\b",
    r"\bblindenmission\b",
    r"\bcbca\b",
    r"\blutheran\b",
    r"\bluth\u00e9rien\b",
    r"\bparoisse\b",       # French: parish
    r"\banglican\b",
    r"\bdioces\b",
]

MUSLIM_KW = [
    r"\bmuslim\b",
    r"\bislam",
    r"\bmusulman",
    r"\bislamique\b",
    r"\baga khan\b",
    r"\bzakat\b",
    r"\bjami\b",
    r"\bmadrasa\b",
    r"\bsecours islamique\b",
    r"\bislamic relief\b",
]

SECULAR_KW = [
    r"\bunited nations\b", r"\bnations unies\b",
    r"\bwfp\b", r"\bpam\b", r"\bprogramme alimentaire\b",
    r"\bfao\b", r"\bwho\b", r"\boms\b",
    r"\bunicef\b", r"\bunhcr\b", r"\bhcr\b",
    r"\bundp\b", r"\bpnud\b", r"\bunfpa\b", r"\bfnuap\b",
    r"\biom\b", r"\boim\b", r"\bunops\b", r"\bocha\b",
    r"\bmsf\b", r"\bm\u00e9decins sans\b", r"\bmedecins sans\b",
    r"\bintersos\b", r"\bcoopi\b", r"\bacted\b", r"\boxfam\b",
    r"\baction contre la faim\b", r"\bacf\b",
    r"\bsolidarit\u00e9s\b", r"\bsolidarites\b",
    r"\bpremi\u00e8re urgence\b", r"\bgiz\b",
    r"\bmercy corps\b", r"\bplan international\b",
    r"\bsave the children\b", r"\birc\b", r"\bnrc\b",
    r"\balima\b", r"\bpeople in need\b", r"\bimmap\b",
    r"\bneem\b", r"\bgoalprime\b", r"\bgoal prime\b",
    r"\brestoration of hope initiative\b", r"\brohi\b",
    r"\bministry\b", r"\bminist\u00e8re\b", r"\bministere\b",
    r"\bgouvernement\b", r"\bgovernment\b", r"\bstate agency\b",
    r"\bphcda\b", r"\bphcmb\b", r"\bsphcda\b",
    r"\bzone de sant\u00e9\b", r"\bzone sante\b",
    r"\bhospital management\b", r"\bnational commission\b",
    r"\bnational population\b", r"\bnational agency\b",
    r"\bvictims support fund\b", r"\beducation board\b",
    r"\bagriculture development programme\b",
    r"\blofepaco\b", r"\bsarcaf\b",
    r"\bicrc\b", r"\bcicr\b", r"\bcroix rouge\b",
    r"\bred cross\b", r"\bred crescent\b",
]


# =============================================================================
# 2.  MANUAL OVERRIDE DICTIONARIES  (Pass 3)
#     Keys: lower-cased, trimmed organisation names or acronyms.
# =============================================================================

NGA_MANUAL = {
    # ── CHRISTIAN ─────────────────────────────────────────────────────────
    "norwegian church aid": "Christian",
    "nca": "Christian",
    "tearfund": "Christian",
    "zoa": "Christian",
    "zoa international": "Christian",
    "malteser international": "Christian",
    "caritas germany": "Christian",
    "caritas nigeria": "Christian",
    "catholic caritas foundation of nigeria": "Christian",
    "ccfn": "Christian",
    "catholic relief services": "Christian",
    "crs": "Christian",
    "jesuit refugee service": "Christian",
    "jrs": "Christian",
    "christian aid": "Christian",
    "christian rural and urban development association of nigeria": "Christian",
    "crudan": "Christian",
    "ekklesiyar yan'uwa a nigeria": "Christian",
    "eyn": "Christian",
    "ecwa": "Christian",
    "samaritan care": "Christian",
    "samaritan care foundation": "Christian",
    "childvoice nigeria": "Christian",
    "childvoice international nigeria": "Christian",
    "mary dinah foundation": "Christian",
    "jireh doo foundation": "Christian",
    "world vision nigeria": "Christian",
    "wvi nigeria": "Christian",
    "lutheran world federation": "Christian",
    "lwf": "Christian",
    "association of evangelicals in africa": "Christian",
    # ── MUSLIM ────────────────────────────────────────────────────────────
    "janna health foundation": "Muslim",
    "albarka health spring foundation": "Muslim",
    "allamin foundation for peace and development": "Muslim",
    "kalthum foundation for peace": "Muslim",
    "federation of muslim women associations in nigeria": "Muslim",
    "fomwan": "Muslim",
    "islamic relief worldwide": "Muslim",
    "islamic relief nigeria": "Muslim",
    "irw": "Muslim",
    "aga khan foundation": "Muslim",
    "akf": "Muslim",
    # ── SECULAR ───────────────────────────────────────────────────────────
    "goalprime organisation nigeria": "Secular",
    "gpon": "Secular",
    "neem foundation": "Secular",
    "restoration of hope initiative": "Secular",
    "rohi": "Secular",
    "nigerian red cross society": "Secular",
    "nrcs": "Secular",
    "mercy corps nigeria": "Secular",
    "acted nigeria": "Secular",
    "intersos nigeria": "Secular",
    "plan international nigeria": "Secular",
    "save the children nigeria": "Secular",
    "international rescue committee": "Secular",
    "irc nigeria": "Secular",
    "norwegian refugee council": "Secular",
    "nrc nigeria": "Secular",
    "oxfam nigeria": "Secular",
    "action against hunger nigeria": "Secular",
    "acf nigeria": "Secular",
    "concern worldwide nigeria": "Secular",
    "international medical corps nigeria": "Secular",
    "samuel hall": "Secular",
    "ground truth solutions": "Secular",
    "reach": "Secular",
    "reach initiative": "Secular",
    "impact initiatives": "Secular",
}


DRC_MANUAL = {
    # ── CHRISTIAN ─────────────────────────────────────────────────────────
    "medair": "Christian",
    "samaritan's purse": "Christian",
    "samaritans purse": "Christian",
    "avsi": "Christian",
    "associazione volontari per il servizio internationale": "Christian",
    "bureau ecuménique d'appui au développement": "Christian",
    "bureau oecuménique d'appui au développement": "Christian",
    "bead": "Christian",
    "centre oeucuménique pour la promotion du monde rural": "Christian",
    "heal africa": "Christian",
    "heal afrique": "Christian",
    "mcc": "Christian",
    "mennonite central committee": "Christian",
    "caritas développement congo": "Christian",
    "caritas developpement congo": "Christian",
    "cadev": "Christian",
    "cdc caritas": "Christian",
    "église du christ au congo": "Christian",
    "eglise du christ au congo": "Christian",
    "ecc": "Christian",
    "kimbanguist community": "Christian",
    "cepac": "Christian",
    "cbca": "Christian",
    "convention baptiste du congo": "Christian",
    "world vision drc": "Christian",
    "world vision rdc": "Christian",
    "wvi rdc": "Christian",
    "adra": "Christian",
    "adra drc": "Christian",
    "crs drc": "Christian",
    "catholic relief services drc": "Christian",
    "tearfund drc": "Christian",
    "zoa drc": "Christian",
    "lutheran world federation drc": "Christian",
    "lwf drc": "Christian",
    "norwegian church aid drc": "Christian",
    "nca drc": "Christian",
    "jrs drc": "Christian",
    # ── MUSLIM ────────────────────────────────────────────────────────────
    "secours islamique france": "Muslim",
    "sif": "Muslim",
    "aga khan foundation drc": "Muslim",
    "akf drc": "Muslim",
    "zakat foundation": "Muslim",
    "muslim aid": "Muslim",
    "islamic relief worldwide drc": "Muslim",
    # ── SECULAR ───────────────────────────────────────────────────────────
    "sarcaf": "Secular",
    "lofepaco": "Secular",
    "programme alimentaire mondial": "Secular",
    "pam": "Secular",
    "organisation internationale pour les migrations": "Secular",
    "oim": "Secular",
    "alliance for international medical action": "Secular",
    "alima": "Secular",
    "people in need": "Secular",
    "pin": "Secular",
    "solidarités international": "Secular",
    "premiere urgence internationale": "Secular",
    "pui": "Secular",
    "msf belgique": "Secular",
    "msf france": "Secular",
    "msf ocg": "Secular",
    "msf oca": "Secular",
    "msf hollande": "Secular",
    "icrc": "Secular",
    "cicr": "Secular",
    "croix rouge de la rdc": "Secular",
    "croix rouge du congo": "Secular",
    "immap": "Secular",
}


# =============================================================================
# 3.  DRC CLUSTER STANDARDISATION  (French variants → English canonical)
#     The DRC cluster column contains many variant spellings of the same cluster.
#     Multisectoral and Coordination rows are excluded from H2 analysis.
# =============================================================================

DRC_CLUSTER_MAP = {
    # Protection
    "protection": "Protection",
    "protection générale": "Protection",
    "protection: protection générale": "Protection",
    "protection de l`enfance": "Protection",
    "protection: protection de l'enfant": "Protection",
    "protection - violences basées sur le genre": "Protection",
    "protection: violences basées sur le genre": "Protection",
    "protection: logement, terre et propriété": "Protection",
    "protection - logement, terre et propriété": "Protection",
    "protection: lutte anti-mines": "Protection",
    "droits humains": "Protection",
    "genre": "Protection",
    # Food Security
    "sécurité alimentaire": "Food Security",
    "sare (sécurité alimentaire et relance économique)": "Food Security",
    # Health
    "santé": "Health",
    "cluster sante": "Health",
    # WASH
    "eau, assainissement et hygiène": "WASH",
    "eau, hygiène et assainissement": "WASH",
    "eau hygiene assenissement": "WASH",
    "eau": "WASH",
    "wash": "WASH",
    "assainissement": "WASH",
    "hygiène & changement de comportement": "WASH",
    "cwg/gttm": "WASH",
    # Nutrition
    "nutrition": "Nutrition",
    # Education
    "education": "Education",
    "cluster education": "Education",
    # Shelter / NFI
    "abris/ame": "Shelter & NFI",
    "abris/ami": "Shelter & NFI",
    "abris et non vivres": "Shelter & NFI",
    "abris": "Shelter & NFI",
    "abri": "Shelter & NFI",
    "ame": "Shelter & NFI",
    "ame et abris": "Shelter & NFI",
    "groupe de travail article ménager essentiel": "Shelter & NFI",
    # Early Recovery
    "relèvement précoce": "Early Recovery",
    # CCCM
    "coordination et gestion des camps": "CCCM",
    "cccm": "CCCM",
    "administration et gestion des sites": "CCCM",
    # Excluded from H2 — multisectoral
    "multisectoriel": "EXCLUDE",
    "multi-sectoriel": "EXCLUDE",
    "multi-setoriel": "EXCLUDE",
    "ms": "EXCLUDE",
    "cash multi-sectoriel": "EXCLUDE",
    "cash": "EXCLUDE",
    "eha, secal": "EXCLUDE",
    "nutrition / santé / wash": "EXCLUDE",
    "santé, nutrition, wash": "EXCLUDE",
    "santé, wash": "EXCLUDE",
    "sante et protection": "EXCLUDE",
    "sante/nutrition /wash /protection": "EXCLUDE",
    # Excluded from H2 — coordination/logistics
    "log": "EXCLUDE",
    "gc": "EXCLUDE",
    "gouvernance": "EXCLUDE",
    "finances": "EXCLUDE",
    "de": "EXCLUDE",
}


def std_drc_cluster(val) -> str:
    if pd.isna(val):
        return np.nan
    key = str(val).lower().strip()
    return DRC_CLUSTER_MAP.get(key, str(val).strip())


# =============================================================================
# 4.  CLASSIFICATION ENGINE
# =============================================================================

def _norm(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).lower().strip()


def _kw_hit(name: str, patterns: list) -> bool:
    return any(re.search(p, name) for p in patterns)


def classify_org(org_name, org_type, manual: dict) -> tuple:
    """
    Five-pass classifier. Returns (faith_code, coding_confidence).

    Pass 1  org_type contains 'government'                   → Secular / High
    Pass 2  org_type contains 'un agency' or 'red cross'     → Secular / High
    Pass 3  normalised name found in manual dict             → code    / High
    Pass 4  keyword match (Christian, Muslim, Secular)       → code    / Medium
    Pass 5  residual                                         → Ambiguous / Low
    """
    t = _norm(org_type)
    n = _norm(org_name)

    if "government" in t:
        return "Secular", "High"
    if any(x in t for x in ("un agency", "red cross", "red crescent")):
        return "Secular", "High"
    if n in manual:
        return manual[n], "High"
    if _kw_hit(n, CHRISTIAN_KW):
        return "Christian", "Medium"
    if _kw_hit(n, MUSLIM_KW):
        return "Muslim", "Medium"
    if _kw_hit(n, SECULAR_KW):
        return "Secular", "Medium"
    return "Ambiguous", "Low"


def code_dataset(df: pd.DataFrame, manual: dict) -> pd.DataFrame:
    """Apply classifier to every row. Adds faith_code, coding_confidence, is_fbo."""
    codes = [
        classify_org(row["organisation"], row.get("org_type", np.nan), manual)
        for _, row in df.iterrows()
    ]
    df = df.copy()
    df["faith_code"]        = [c[0] for c in codes]
    df["coding_confidence"] = [c[1] for c in codes]
    df["is_fbo"]            = df["faith_code"].isin(["Christian", "Muslim"]).astype(int)
    return df


# =============================================================================
# 5.  AGGREGATION
# =============================================================================

def fbo_share(df: pd.DataFrame, unit_col: str) -> pd.DataFrame:
    """
    Deduplicate to unique org × unit, then compute:
      fbo_share_conservative = n_fbo / (n_fbo + n_secular)  [Ambiguous excluded]
      fbo_share_inclusive    = n_fbo / n_total_raw           [Ambiguous in denom]
    """
    deduped = df[["organisation", unit_col, "faith_code"]].drop_duplicates(
        subset=["organisation", unit_col]
    )
    full = (
        deduped.groupby(unit_col, observed=True)
        .agg(n_total_raw=("faith_code", "count"),
             n_ambiguous=("faith_code", lambda x: (x == "Ambiguous").sum()))
        .reset_index()
    )
    cls = deduped[deduped["faith_code"] != "Ambiguous"]
    summary = (
        cls.groupby(unit_col, observed=True)
        .agg(n_orgs_classified=("faith_code", "count"),
             n_christian=("faith_code", lambda x: (x == "Christian").sum()),
             n_muslim   =("faith_code", lambda x: (x == "Muslim").sum()),
             n_fbo      =("faith_code", lambda x: x.isin(["Christian","Muslim"]).sum()),
             n_secular  =("faith_code", lambda x: (x == "Secular").sum()))
        .reset_index()
        .merge(full, on=unit_col, how="left")
    )
    summary["fbo_share_conservative"] = (
        summary["n_fbo"] / summary["n_orgs_classified"].replace(0, np.nan)
    )
    summary["fbo_share_inclusive"] = (
        summary["n_fbo"] / summary["n_total_raw"].replace(0, np.nan)
    )
    summary["log_total_orgs"] = np.log(summary["n_total_raw"] + 1)
    return summary


# =============================================================================
# 6.  OLS WITH HC3 ROBUST STANDARD ERRORS
# =============================================================================

def _robust_table(model, label: str) -> pd.DataFrame:
    """Coefficient table with HC3 robust SEs."""
    from scipy.stats import t as tdist
    hc3  = cov_hc3(model)
    se   = np.sqrt(np.diag(hc3))
    est  = model.params.values
    tval = est / se
    pval = 2 * (1 - tdist.cdf(np.abs(tval), df=model.df_resid))
    return pd.DataFrame({
        "model":        label,
        "term":         model.params.index,
        "estimate":     est,
        "std_error_hc3": se,
        "t_stat":       tval,
        "p_value":      pval,
        "r_squared":    model.rsquared,
        "adj_r_squared":model.rsquared_adj,
        "n":            int(model.nobs),
    })


def run_ols_nigeria(nga_lga: pd.DataFrame,
                    nga_raw: pd.DataFrame,
                    muslim_df: pd.DataFrame) -> pd.DataFrame:
    """Nigeria OLS: M1–M4 (H3) and H1-standalone."""
    # Detect columns
    state_col  = next(c for c in nga_raw.columns if re.search(r"adm1|state", c, re.I))
    lga_col    = next(c for c in nga_raw.columns if re.search(r"adm2|lga",   c, re.I))
    sector_col = next(c for c in nga_raw.columns if re.search(r"cluster",    c, re.I))

    lga_state = (nga_raw[[lga_col, state_col]]
                 .rename(columns={lga_col: "lga", state_col: "state"})
                 .drop_duplicates())
    sector_bw = (nga_raw.groupby(lga_col)[sector_col].nunique()
                 .reset_index()
                 .rename(columns={lga_col: "lga", sector_col: "sector_breadth"}))

    unit_col = nga_lga.columns[0]
    reg = (nga_lga.rename(columns={unit_col: "lga"})
           .merge(lga_state,  on="lga",      how="left")
           .merge(muslim_df.rename(columns={"province": "state"}), on="state", how="left")
           .merge(sector_bw,  on="lga",      how="left")
           .dropna(subset=["fbo_share_conservative", "muslim_share"]))

    print(f"  Nigeria regression sample: {len(reg)} LGAs")

    specs = {
        "M1_bivariate":      "fbo_share_conservative ~ muslim_share",
        "M2_org_density":    "fbo_share_conservative ~ muslim_share + log_total_orgs",
        "M3_sector_breadth": "fbo_share_conservative ~ muslim_share + log_total_orgs + sector_breadth",
        "M4_state_fe":       "fbo_share_conservative ~ muslim_share + log_total_orgs + C(state)",
        "H1_standalone":     "fbo_share_conservative ~ log_total_orgs",
    }
    tables = []
    for label, formula in specs.items():
        m = smf.ols(formula, data=reg).fit()
        tables.append(_robust_table(m, label))
        print(f"  {label}: R²={m.rsquared:.3f} | log_orgs coef={m.params.get('log_total_orgs', np.nan):.3f}")
    return pd.concat(tables, ignore_index=True)


def run_ols_drc(drc_terr: pd.DataFrame,
                drc_raw:  pd.DataFrame,
                muslim_df: pd.DataFrame,
                min_orgs: int = 5) -> pd.DataFrame:
    """
    DRC OLS: M1–M3 (H3) and H1-standalone.
    M4 (province FE) omitted: muslim_share is province-level → rank-deficient
    when province FEs are included (no within-province variation).
    """
    terr_col   = next(c for c in drc_raw.columns if re.search(r"^territoire$", c, re.I))
    prov_col   = next(c for c in drc_raw.columns if re.search(r"^province$",   c, re.I))
    sector_col = next(c for c in drc_raw.columns if re.search(r"^cluster$",    c, re.I))

    terr_prov = (drc_raw[[terr_col, prov_col]]
                 .rename(columns={terr_col: "territoire", prov_col: "province"})
                 .drop_duplicates())
    sector_bw = (drc_raw.groupby(terr_col)[sector_col].nunique()
                 .reset_index()
                 .rename(columns={terr_col: "territoire", sector_col: "sector_breadth"}))

    unit_col = drc_terr.columns[0]
    reg = (drc_terr.rename(columns={unit_col: "territoire"})
           .merge(terr_prov,  on="territoire", how="left")
           .merge(muslim_df,  on="province",   how="left")
           .merge(sector_bw,  on="territoire", how="left")
           .dropna(subset=["fbo_share_conservative", "muslim_share"]))
    reg = reg[reg["n_total_raw"] >= min_orgs].copy()
    print(f"  DRC regression sample: {len(reg)} territoires (≥{min_orgs} org floor)")

    specs = {
        "M1_bivariate":      "fbo_share_conservative ~ muslim_share",
        "M2_org_density":    "fbo_share_conservative ~ muslim_share + log_total_orgs",
        "M3_sector_breadth": "fbo_share_conservative ~ muslim_share + log_total_orgs + sector_breadth",
        "H1_standalone":     "fbo_share_conservative ~ log_total_orgs",
    }
    tables = []
    for label, formula in specs.items():
        m = smf.ols(formula, data=reg).fit()
        tables.append(_robust_table(m, label))
        print(f"  {label}: R²={m.rsquared:.3f} | muslim coef={m.params.get('muslim_share', np.nan):.3f}")
    return pd.concat(tables, ignore_index=True)


# =============================================================================
# 7.  CHI-SQUARE TEST  (H2: Sector Specialisation)
# =============================================================================

def run_chisq(df_coded: pd.DataFrame,
              country: str,
              cluster_col: str = "cluster",
              cluster_map: dict = None) -> pd.DataFrame:
    """
    Test independence of org type (FBO vs NFBO) and humanitarian sector.
    Ambiguous, Government, and UN Agency rows excluded.
    Returns the contingency table.
    """
    sub = df_coded[df_coded["faith_code"].isin(["Christian", "Muslim", "Secular"])].copy()
    sub["org_broad"] = sub["faith_code"].apply(
        lambda x: "FBO" if x in ("Christian", "Muslim") else "NFBO"
    )
    if cluster_map:
        sub[cluster_col] = sub[cluster_col].apply(
            lambda v: cluster_map.get(_norm(v), v) if pd.notna(v) else np.nan
        )
        sub = sub[sub[cluster_col] != "EXCLUDE"]
    sub = sub.dropna(subset=[cluster_col])

    ct = pd.crosstab(sub["org_broad"], sub[cluster_col])
    chi2, p, dof, _ = chi2_contingency(ct)
    print(f"\n  {country} H2 — χ²={chi2:.1f}, df={dof}, p={p:.4f}")
    print("  Row proportions (%%):") 
    print((ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_string())
    return ct


# =============================================================================
# 8.  MAIN
# =============================================================================

def main():
    args   = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Ohajionu (2026) — Replication Script")
    print("=" * 60)

    # Load Muslim share inputs
    nga_muslim = pd.read_csv(args.nga_muslim)
    drc_muslim = pd.read_csv(args.drc_muslim)
    for name, df in [("--nga_muslim", nga_muslim), ("--drc_muslim", drc_muslim)]:
        assert {"province","muslim_share"}.issubset(df.columns), \
            f"{name} must contain columns: province, muslim_share"

    # =========================================================================
    # NIGERIA
    # =========================================================================
    print("\n[Nigeria]")
    nga = pd.read_csv(args.nga, low_memory=False)
    print(f"  {len(nga):,} rows | {nga['organisation'].nunique():,} unique orgs")

    nga_coded = code_dataset(nga, NGA_MANUAL)
    nga_coded.to_csv(outdir / "nga_3w_faith_coded_v2.csv", index=False)
    print("  Saved: nga_3w_faith_coded_v2.csv")

    nga_orgs = (nga_coded
                .sort_values("coding_confidence",
                             key=lambda s: s.map({"High":0,"Medium":1,"Low":2}))
                .drop_duplicates("organisation")
                [["organisation","org_type","faith_code","coding_confidence"]]
                .sort_values("organisation").reset_index(drop=True))
    nga_orgs.to_csv(outdir / "nga_org_faithcodes_v2.csv", index=False)
    print("  Saved: nga_org_faithcodes_v2.csv")

    # Classification summary
    cts = (nga_coded.drop_duplicates("organisation")["faith_code"]
           .value_counts().reset_index())
    cts["pct"] = (cts["count"] / cts["count"].sum() * 100).round(1)
    print("\n  Classification (unique orgs):\n", cts.to_string(index=False))

    lga_col = next(c for c in nga.columns if re.search(r"adm2|lga", c, re.I))
    nga_lga = fbo_share(nga_coded, unit_col=lga_col)
    nga_lga.to_csv(outdir / "nga_lga_summary.csv", index=False)
    print(f"\n  Saved: nga_lga_summary.csv ({len(nga_lga)} LGAs)")

    cluster_col_nga = next(c for c in nga.columns if re.search(r"cluster", c, re.I))
    nga_ct = run_chisq(nga_coded, "Nigeria", cluster_col=cluster_col_nga)
    nga_ct.to_csv(outdir / "nga_chisq_sector.csv")
    print("  Saved: nga_chisq_sector.csv")

    print("\n  OLS (Nigeria):")
    nga_ols = run_ols_nigeria(nga_lga, nga, nga_muslim)
    nga_ols.to_csv(outdir / "nga_ols_results.csv", index=False)
    print("  Saved: nga_ols_results.csv")

    # =========================================================================
    # DRC
    # =========================================================================
    print("\n[DRC]")
    drc = pd.read_csv(args.drc, low_memory=False)
    pre = len(drc)
    drc = drc[drc["organisation"].str.lower().str.strip() != "autre"].copy()
    print(f"  {pre:,} rows | {pre-len(drc)} 'Autre' removed | "
          f"{len(drc):,} retained | {drc['organisation'].nunique():,} unique orgs")

    drc_coded = code_dataset(drc, DRC_MANUAL)
    drc_coded.to_csv(outdir / "drc_3w_faith_coded_v2.csv", index=False)
    print("  Saved: drc_3w_faith_coded_v2.csv")

    drc_orgs = (drc_coded
                .sort_values("coding_confidence",
                             key=lambda s: s.map({"High":0,"Medium":1,"Low":2}))
                .drop_duplicates("organisation")
                [["organisation","org_type","faith_code","coding_confidence"]]
                .sort_values("organisation").reset_index(drop=True))
    drc_orgs.to_csv(outdir / "drc_org_faithcodes_v2.csv", index=False)
    print("  Saved: drc_org_faithcodes_v2.csv")

    cts = (drc_coded.drop_duplicates("organisation")["faith_code"]
           .value_counts().reset_index())
    cts["pct"] = (cts["count"] / cts["count"].sum() * 100).round(1)
    print("\n  Classification (unique orgs):\n", cts.to_string(index=False))

    terr_col = next(c for c in drc.columns if re.search(r"^territoire$", c, re.I))
    drc_terr = fbo_share(drc_coded, unit_col=terr_col)
    drc_terr.to_csv(outdir / "drc_terr_summary.csv", index=False)
    print(f"\n  Saved: drc_terr_summary.csv ({len(drc_terr)} territoires)")

    # H2: standardise cluster column before chi-square
    drc_coded["cluster_std"] = drc_coded["cluster"].apply(std_drc_cluster)
    drc_ct = run_chisq(drc_coded, "DRC",
                       cluster_col="cluster_std",
                       cluster_map=None)   # already standardised
    drc_ct.to_csv(outdir / "drc_chisq_sector.csv")
    print("  Saved: drc_chisq_sector.csv")

    print("\n  OLS (DRC):")
    drc_ols = run_ols_drc(drc_terr, drc, drc_muslim)
    drc_ols.to_csv(outdir / "drc_ols_results.csv", index=False)
    print("  Saved: drc_ols_results.csv")

    print(f"\n{'='*60}")
    print(f"Done. All outputs written to: {outdir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
