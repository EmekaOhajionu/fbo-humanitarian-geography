"""
Nigeria 3W Geolocation Join Script
====================================
Joins the compiled nga_3w_master.csv to a Nigeria LGA shapefile,
adding LGA polygon geometries and centroid coordinates (lat/lon)
to every row. Output is both a GeoJSON and a flat CSV with coordinates.

SETUP — download the shapefile first:
  Option A (recommended): OCHA Common Operational Dataset
    https://data.humdata.org/dataset/nigeria-admin-level-0-1-2-3-boundary-polygons-lines-and-places
    → Download: "nga_adm_osgof_20190417_SHP.zip"
    → Unzip and point SHAPEFILE_PATH to the ADM2 .shp file

  Option B: geoBoundaries (open license)
    https://www.geoboundaries.org/countryDownloads.html
    → Search Nigeria → ADM2 → download GeoJSON
    → Point SHAPEFILE_PATH to the .geojson file

REQUIREMENTS:
  pip install geopandas pandas
"""

import pandas as pd
import geopandas as gpd
import os

# ── CONFIGURATION — edit these paths ──────────────────────────────────────────
MASTER_CSV     = "nga_3w_master.csv"          # your compiled master dataset
SHAPEFILE_PATH = "nga_adm2.shp"               # or .geojson — ADM2 = LGA level
OUTPUT_CSV     = "nga_3w_master_geolocated.csv"
OUTPUT_GEOJSON = "nga_3w_master_geolocated.geojson"

# Column names in your shapefile that contain:
#   - the LGA name  (check with: gdf.columns)
#   - the LGA pcode (check with: gdf.columns)
# Common names across OCHA and geoBoundaries shapefiles:
SHAPE_LGA_NAME_COL  = "shapeName"    # geoBoundaries uses "shapeName"
SHAPE_LGA_PCODE_COL = "shapeID"      # geoBoundaries uses "shapeID"
# For OCHA COD shapefile, these are typically:
# SHAPE_LGA_NAME_COL  = "LGA"
# SHAPE_LGA_PCODE_COL = "LGA_PCODE"
# ──────────────────────────────────────────────────────────────────────────────


def load_shapefile(path):
    print(f"Loading shapefile: {path}")
    gdf = gpd.read_file(path)
    print(f"  Shapefile CRS: {gdf.crs}")
    print(f"  Shapefile columns: {list(gdf.columns)}")
    print(f"  Total LGA polygons: {len(gdf)}")
    # Reproject to WGS84 (EPSG:4326) for standard lat/lon
    if gdf.crs and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
        print("  Reprojected to WGS84 (EPSG:4326)")
    return gdf


def add_centroids(gdf):
    """Add centroid latitude and longitude columns."""
    centroids = gdf.geometry.centroid
    gdf = gdf.copy()
    gdf["centroid_lon"] = centroids.x
    gdf["centroid_lat"] = centroids.y
    return gdf


def join_on_pcode(df, gdf):
    """
    Primary join strategy: match on LGA p-code.
    P-codes are standardized identifiers — most reliable.
    """
    print("\nStrategy 1: Joining on LGA p-code...")
    
    # Normalize pcode format (strip whitespace, uppercase)
    df["lga_pcode_clean"]  = df["lga_pcode"].astype(str).str.strip().str.upper()
    gdf["pcode_clean"]     = gdf[SHAPE_LGA_PCODE_COL].astype(str).str.strip().str.upper()
    
    merged = df.merge(
        gdf[["pcode_clean", "centroid_lon", "centroid_lat", "geometry"]],
        left_on="lga_pcode_clean",
        right_on="pcode_clean",
        how="left"
    )
    
    matched = merged["centroid_lat"].notna().sum()
    total   = len(merged)
    print(f"  Matched: {matched:,} / {total:,} rows ({matched/total*100:.1f}%)")
    return merged, matched


def join_on_name(df, gdf, already_matched_mask):
    """
    Fallback strategy: match on LGA name (case-insensitive).
    Used only for rows that didn't match on p-code.
    """
    print("\nStrategy 2: Fallback join on LGA name (for unmatched rows)...")
    
    gdf["lga_name_clean"] = gdf[SHAPE_LGA_NAME_COL].str.strip().str.lower()
    
    unmatched = df[~already_matched_mask].copy()
    unmatched["lga_clean"] = unmatched["lga"].str.strip().str.lower()
    
    fallback = unmatched.merge(
        gdf[["lga_name_clean", "centroid_lon", "centroid_lat", "geometry"]],
        left_on="lga_clean",
        right_on="lga_name_clean",
        how="left"
    )
    
    matched = fallback["centroid_lat"].notna().sum()
    print(f"  Additionally matched: {matched:,} rows via name")
    return fallback


def main():
    # ── Load data ──────────────────────────────────────────────────────────────
    if not os.path.exists(MASTER_CSV):
        raise FileNotFoundError(f"Master CSV not found: {MASTER_CSV}")
    if not os.path.exists(SHAPEFILE_PATH):
        raise FileNotFoundError(
            f"Shapefile not found: {SHAPEFILE_PATH}\n"
            "Please download the Nigeria ADM2 shapefile first.\n"
            "See instructions at the top of this script."
        )

    print("Loading master dataset...")
    df = pd.read_csv(MASTER_CSV)
    print(f"  Rows: {len(df):,} | Unique LGAs: {df['lga'].nunique()}")

    gdf = load_shapefile(SHAPEFILE_PATH)
    gdf = add_centroids(gdf)

    # ── Join on p-code (primary) ───────────────────────────────────────────────
    merged, n_pcode_matched = join_on_pcode(df, gdf)
    pcode_matched_mask = merged["centroid_lat"].notna()

    # ── Join on name (fallback for unmatched) ──────────────────────────────────
    if (~pcode_matched_mask).sum() > 0:
        fallback = join_on_name(
            merged[~pcode_matched_mask].drop(columns=["centroid_lon","centroid_lat","geometry"], errors="ignore"),
            gdf,
            already_matched_mask=pcode_matched_mask[~pcode_matched_mask]
        )
        # Combine matched and fallback
        final = pd.concat([
            merged[pcode_matched_mask],
            fallback
        ], ignore_index=True)
    else:
        final = merged

    # ── Clean up helper columns ────────────────────────────────────────────────
    drop_cols = ["lga_pcode_clean", "pcode_clean", "lga_clean", "lga_name_clean"]
    final = final.drop(columns=[c for c in drop_cols if c in final.columns])

    # ── Final match summary ────────────────────────────────────────────────────
    total_matched = final["centroid_lat"].notna().sum()
    total_rows    = len(final)
    print(f"\n── FINAL MATCH SUMMARY ──────────────────────────────────────")
    print(f"  Total rows:          {total_rows:,}")
    print(f"  Geolocated rows:     {total_matched:,} ({total_matched/total_rows*100:.1f}%)")
    print(f"  Unmatched rows:      {total_rows - total_matched:,}")
    
    unmatched_lgas = final[final["centroid_lat"].isna()]["lga"].unique()
    if len(unmatched_lgas) > 0:
        print(f"  Unmatched LGAs ({len(unmatched_lgas)}): {sorted(unmatched_lgas.tolist())}")

    # ── Save flat CSV (with coordinates, no geometry column) ──────────────────
    csv_out = final.drop(columns=["geometry"], errors="ignore")
    csv_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n  Saved CSV:     {OUTPUT_CSV}")

    # ── Save GeoJSON (with polygon geometry for mapping) ──────────────────────
    if "geometry" in final.columns:
        geo_out = gpd.GeoDataFrame(final, geometry="geometry", crs="EPSG:4326")
        geo_out.to_file(OUTPUT_GEOJSON, driver="GeoJSON")
        print(f"  Saved GeoJSON: {OUTPUT_GEOJSON}")
    
    print("\nDone. You can now load the GeoJSON in QGIS, ArcGIS, or any mapping tool.")
    print("The CSV contains centroid_lat and centroid_lon columns for each LGA.")


if __name__ == "__main__":
    main()
