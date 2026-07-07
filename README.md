# Replication archive: Where Do Faith-Based Organizations Go?

Supply-side analysis of faith-based organization distribution in Northeast Nigeria and the Democratic Republic of the Congo (DRC), using OCHA 3W operational-presence data.

## Version 1.1.0 (corrected)

This version corrects a data error present in the earlier release and updates the analysis accordingly.

**Correction.** The province-level Muslim-share file used for the DRC co-religionist test had its Muslim-share column misaligned relative to the province codes. Muslim share has been recomputed directly from the EDS-RDC 2023 to 2024 individual recode (religion variable, survey weights, aggregated by province). In the corrected data Maniema is the most-Muslim province at 17.6 per cent, consistent with its established status; the earlier file wrongly assigned the maximum to Sankuru.

**Effect on results.** The gap-filling and sector-specialization findings are unchanged. The Nigeria co-religionist result is essentially unchanged and robust. The DRC co-religionist result changes in interpretation: with corrected data and a leave-one-out test, the apparent positive association is shown to depend entirely on Maniema and is not a generalizable mechanism.

## Contents

### scripts/
- `analysis_final.py` computes all summaries, regressions, and chi-square tests on the corrected data.
- `fig_make.py` and `fig_map.py` generate the figures.
- `faith_coding_nga_drc.py` implements the five-pass faith classification.

### data/
- `drc_province_muslim_authoritative.csv` corrected province Muslim shares from the EDS-RDC recode.
- `nga_lga_summary.csv`, `drc_terr_summary.csv` unit-level analytical data.
- `nga_sector_shares.csv`, `drc_sector_shares.csv` sector contingency shares.
- `key_results.json` headline coefficients and test statistics.

## Reproduce

```
python scripts/analysis_final.py    # summaries, regressions, chi-square
python scripts/fig_make.py          # figures 1 to 4
python scripts/fig_map.py           # study-area map
```

The raw OCHA 3W files and the DHS and EDS-RDC microdata are obtained from the Humanitarian Data Exchange and the DHS Program respectively; paths are set at the top of each script.

## Citation

Cite via the DOI shown on the Zenodo record.
