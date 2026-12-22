"""
sombench_to_geotiff.py
graham.mackintosh@nasa.gov

THIS IS AN INITIAL HACK WITH LITTLE OR NO INVESTIGATION INTO SCIENTIFIC
VALIDATION OR INTEPRETATION OF THE SOMBENCH DATA WITHIN THE CONTEXT OF
CMS. THE MAIN OBJECTIVE IS TO TEST THE PRAGMATICS OF SOMBENCH
TILE BUNDLE DOWNLOAD AND PARSING.

This script converts SomBench tiles, selected through a SomBench Parquet catalog, into
georeferenced GeoTIFFs for experimental import into the NASA CMS.

The Parquet catalog (WAC_LowRes.parquet or NAC_HighRes.parquet) holds one row
per tile; namely, the relative paths to each modality's netCDF file ({MODALITY}_TILE),
the LTM zone or polar cap (LTM_CODE), projected bounds (BOUNDS_*), corner
latitude and longitude, viewing geometry and the data split. It holds no
pixel image data; the imagery lives in the netCDF files that it points to.

SomBench tile files (per the SomBench dataset card and data paper):
(Ref: https://huggingface.co/nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model/blob/main/NI_LFM_Technical_Report.pdf)
  * one netCDF4 file per tile per modality
  * 1-D "x" and "y" coordinate vectors holding pixel-CENTER coordinates in the
    tile's projected CRS
  * global attributes: "crs" (WKT), "pix_res_x", "pix_res_y", "band_names"

Concerning the command line arguments... 
note that all but "tile", "warp", and "preview" take the Parquet catalog as input.

  inspect     summarize the catalog and report which tile files are present
  validate    check the catalog's projected bounds against its lat/lon corners
  footprints  write tile outlines as GeoJSON and KML (needs no tile files)
  fetch       download the tile files the catalog lists (needs network access)
  convert     convert every selected tile to its own GeoTIFF
  mosaic      convert the selected tiles and mosaic them per projection zone
  tile        convert one netCDF tile file
  warp        reproject a GeoTIFF to a lunar geographic CRS (IAU_2015:30100)
  preview     create a contrast-stretched 8-bit copy for image display

Requires: numpy, pandas, pyarrow, pyproj, rasterio
Also, for reading tiles : xarray, h5netcdf, hdf5plugin


Run these commands from the project folder. Each command includes a short description.

# Download the NAC catalog
Invoke-WebRequest "https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-pretraining-data/resolve/main/NAC_HighRes/NAC_HighRes.parquet" -OutFile "NAC_HighRes.parquet" 

# Summarize the catalog and check which tile files are local
python sombench_to_geotiff.py inspect NAC_HighRes.parquet 

# Download the catalog's NAC tiles
python sombench_to_geotiff.py fetch NAC_HighRes.parquet --modalities NAC 

# Confirm the NAC tiles are present
python sombench_to_geotiff.py inspect NAC_HighRes.parquet 

# Convert NAC tiles to GeoTIFFs in their native projections
python sombench_to_geotiff.py convert NAC_HighRes.parquet --modalities NAC --out_dir output_nac 

# Reproject to lunar geographic coordinates with nearest-neighbor sampling to retain source values
python sombench_to_geotiff.py warp output_nac\\nac\\M189321511_r15560_c2424.tif output_nac\\nac\\M189321511_r15560_c2424_lunar_geographic_test.tif --categorical

# Make a contrast-stretched display copy; use the original for science data
python sombench_to_geotiff.py preview output_nac\\nac\\M189321511_r15560_c2424_lunar_geographic_test.tif output_nac\\nac\\M189321511_r15560_c2424_preview.tif

# EK (11/24/26): Interactive, single-command recursive CMS batch conversion.
# Batch convert all SomBench tiles in a user-prompted folder to GeoTIFFs for CMS
# Open a source-folder dialog and an output-folder dialog:
python sombench_to_geotiff.py batch

# Create a display-only image copy without changing scientific source values.
python "C:\\path\\to\\sombench_to_geotiff.py" preview "C:\\path\\to\\input_lunar_geographic.tif" "C:\\path\\to\\output_cms_preview.tif"


High-Level Procedure
File: CMS Pipeline - SomBench Tile Ingestion into CMS

A. Select the SomBench input folder and CMS preview output folder.
(Via command-line arguments or GUI dialog)

B. Batch-discover SomBench tiles recursively within the input directory.

C. Load each netCDF tile data and extract spatial coordinates/CRS.

D. Apply contrast stretching using low and high percentiles.

E. Generate and save georeferenced GeoTIFFs with metadata tags.

F. Generate KML ground overlays (unless disabled).

G. Report summary of successful processes, warnings, and failures.


"""

import argparse
import json
import math
import os
import re
import sys
import urllib.request
from xml.sax.saxutils import escape

# EK (11/24/26): Allow lunar source CRSs to reprojection to geographic longitude/latitude previews.
os.environ["PROJ_IGNORE_CELESTIAL_BODY"] = "YES"

import numpy as np
import pandas as pd
from pyproj import CRS as ProjCRS
from pyproj import Transformer

GEOGRAPHIC_MOON = "IAU_2015:30100"  # Moon (2015) sphere, planetocentric
MOON_RADIUS_M = 1737400.0
HF_BASE = ("https://huggingface.co/datasets/nasa-ibm-ai4science/"
           "Sombench-pretraining-data/resolve/main")

# I think that these are layers whose values are class labels or masks, 
# so they must never be interpolated during reprojection.
CATEGORICAL = {"geomap", "psr", "craters"}

# These appear to be catalog columns that should be copied into each GeoTIFF as metadata tags.
PROVENANCE_COLUMNS = ["PRODUCT_ID", "ROW", "COL", "LTM_CODE", "DATASET",
                      "INCIDENCE_ANGLE", "EMISSION_ANGLE", "PHASE_ANGLE",
                      "SUB_SOLAR_GROUND_AZIMUTH", "SUB_SOLAR_LATITUDE",
                      "SUB_SOLAR_LONGITUDE"]


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
def load_catalog(path):
    df = pd.read_parquet(path)
    required = {"PRODUCT_ID", "LTM_CODE", "BOUNDS_XMIN", "BOUNDS_XMAX",
                "BOUNDS_YMIN", "BOUNDS_YMAX"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not a SomBench catalog; missing columns {sorted(missing)}")
    return df


def tile_columns(df):
    """Modality keys present in the catalog, e.g. ['NAC', 'DTM_3M', ...]."""
    return [c[:-5] for c in df.columns if c.endswith("_TILE") and c != "METADATA_TILE"]


def track_name(catalog_path):
    """'NAC_HighRes' or 'WAC_LowRes', taken from the catalog file name."""
    stem = os.path.splitext(os.path.basename(catalog_path))[0]
    for track in ("NAC_HighRes", "WAC_LowRes"):
        if track.lower() in stem.lower():
            return track
    return stem

# basic file path parsing helper...
def default_root(catalog_path):
    return os.path.dirname(os.path.abspath(catalog_path))

# This reflects my interpretation of table 3 (C_LON, C_LAT) of the above mentioned technical paper
def select_rows(df, product_ids=None, zones=None, bbox=None, split=None):
    """I took bbox is (lon_min, lat_min, lon_max, lat_max) in degrees, -180..180."""
    if product_ids:
        df = df[df["PRODUCT_ID"].isin(product_ids)]
    if zones:
        df = df[df["LTM_CODE"].isin(zones)]
    if split:
        df = df[df["DATASET"].isin(split)]
    if bbox:
        lon0, lat0, lon1, lat1 = bbox
        df = df[df["CENTER_LONGITUDE"].between(lon0, lon1)
                & df["CENTER_LATITUDE"].between(lat0, lat1)]
    return df


def resolve_modalities(df, modalities):
    available = tile_columns(df)
    if not modalities or [m.lower() for m in modalities] == ["all"]:
        return available
    wanted = [m.upper() for m in modalities]
    unknown = [m for m in wanted if m not in available]
    if unknown:
        raise KeyError(f"modalities {unknown} not in catalog; available: {available}")
    return wanted


# ---------------------------------------------------------------------------
# Projections - I don't know anything about the projections that
# CMS expects, so this section will almost certainly need to be heavily modified
# ---------------------------------------------------------------------------
def ltm_crs(code):
    """
    CRS for a Lunar Transverse Mercator zone code such as 'LTM_16N'.

    USGS TM 11-E1 (McClernan et al., 2025): 45 zones of 8 degrees in each
    hemisphere, central meridian -180 + 8n - 4, scale factor 0.999, false
    easting 250 km, false northing 0 (north) or 2,500 km (south), on the
    1,737.4 km lunar sphere. The validate mode checks these parameters
    against each catalog's own corner coordinates.

    Polar caps (LPS_N, LPS_S) return None: their parameters are not inferred
    here, and the tiles' own WKT is used instead.
    """
    m = re.fullmatch(r"LTM_(\d{1,2})([NS])", str(code))
    if not m:
        return None
    zone, hemi = int(m.group(1)), m.group(2)
    if not 1 <= zone <= 45:
        raise ValueError(f"LTM zone out of range: {code}")
    lon0 = -180 + 8 * zone - 4
    y0 = 0 if hemi == "N" else 2500000
    return ProjCRS.from_proj4(
        f"+proj=tmerc +lat_0=0 +lon_0={lon0} +k=0.999 +x_0=250000 +y_0={y0} "
        f"+R={MOON_RADIUS_M} +units=m +no_defs")


def to_geographic(crs, xs, ys):
    t = Transformer.from_crs(crs, ProjCRS.from_user_input(GEOGRAPHIC_MOON), always_xy=True)
    return t.transform(xs, ys)


def ground_offset_m(lon_a, lat_a, lon_b, lat_b):
    """Approximate ground distance in meters between two nearby points."""
    k = math.pi / 180.0 * MOON_RADIUS_M
    dy = (lat_a - lat_b) * k
    dx = (lon_a - lon_b) * k * math.cos(math.radians((lat_a + lat_b) / 2))
    return math.hypot(dx, dy)


def bounds_crs(row, tol_m=10.0):
    """
    Find the LTM zone whose projection the catalog's BOUNDS_* are actually in.

    LTM_CODE records the zone a tile lies in, but BOUNDS_* (and the tile's
    pixel grid) are in the projection of the source EDR's strip, which can be
    a neighboring zone. I decided to try the zone named by LTM_CODE first, 
    then every zone in the same hemisphere.
    The first try whose inverse projection of the bounds center lands within 
    tol_m of the catalog center is returned as (crs, zone_label, offset_m). 
    
    BUT!!! Polar caps return (None, LTM_CODE, None).
    """
    code = str(row["LTM_CODE"])
    m = re.fullmatch(r"LTM_(\d{1,2})([NS])", code)
    if not m:
        return None, code, None
    hemi = m.group(2)
    cx = (row["BOUNDS_XMIN"] + row["BOUNDS_XMAX"]) / 2
    cy = (row["BOUNDS_YMIN"] + row["BOUNDS_YMAX"]) / 2
    zones = [int(m.group(1))] + [z for z in range(1, 46) if z != int(m.group(1))]
    best = None
    for z in zones:
        label = f"LTM_{z}{hemi}"
        crs = ltm_crs(label)
        lon, lat = to_geographic(crs, [cx], [cy])
        off = ground_offset_m(lon[0], lat[0], row["CENTER_LONGITUDE"], row["CENTER_LATITUDE"])
        if off <= tol_m:
            return crs, label, off
        if best is None or off < best[2]:
            best = (crs, label, off)
    return best


def footprint_ring(row, densify=20):
    """Tile outline as a closed lon/lat ring, or None for polar caps."""
    crs, _, off = bounds_crs(row)
    x0, x1, y0, y1 = row["BOUNDS_XMIN"], row["BOUNDS_XMAX"], row["BOUNDS_YMIN"], row["BOUNDS_YMAX"]
    if crs is not None and off > 10.0:
        crs = None  # no zone reproduces the catalog center: fall back to corners
    if crs is None:
        if {"UPPER_LEFT_LONGITUDE", "LOWER_RIGHT_LONGITUDE"} <= set(row.index):
            l, t = row["UPPER_LEFT_LONGITUDE"], row["UPPER_LEFT_LATITUDE"]
            r, b = row["LOWER_RIGHT_LONGITUDE"], row["LOWER_RIGHT_LATITUDE"]
            return [(l, t), (r, t), (r, b), (l, b), (l, t)], "corner-rectangle"
        return None, "unavailable"
    s = np.linspace(0, 1, densify + 1)[:-1]
    xs = np.concatenate([x0 + (x1 - x0) * s, np.full_like(s, x1), x1 - (x1 - x0) * s, np.full_like(s, x0)])
    ys = np.concatenate([np.full_like(s, y1), y1 - (y1 - y0) * s, np.full_like(s, y0), y0 + (y1 - y0) * s])
    lon, lat = to_geographic(crs, xs, ys)
    ring = list(zip(np.round(lon, 8), np.round(lat, 8)))
    return ring + [ring[0]], "projected-bounds"


# ---------------------------------------------------------------------------
# Catalog-only modes: inspect, validate, footprints, fetch
# ---------------------------------------------------------------------------
def inspect(catalog, root=None):
    df = load_catalog(catalog)
    root = root or default_root(catalog)
    mods = tile_columns(df)
    print(f"catalog : {catalog}")
    print(f"track   : {track_name(catalog)}")
    print(f"tiles   : {len(df)}   zones: {df['LTM_CODE'].nunique()}   "
          f"source images: {df['PRODUCT_ID'].nunique()}")
    if "DATASET" in df:
        print("splits  : " + ", ".join(f"{k}={v}" for k, v in df["DATASET"].value_counts().items()))
    print(f"lat     : {df['CENTER_LATITUDE'].min():.3f} to {df['CENTER_LATITUDE'].max():.3f}   "
          f"lon: {df['CENTER_LONGITUDE'].min():.3f} to {df['CENTER_LONGITUDE'].max():.3f}")
    width = (df["BOUNDS_XMAX"] - df["BOUNDS_XMIN"]).median()
    height = (df["BOUNDS_YMAX"] - df["BOUNDS_YMIN"]).median()
    print(f"extent  : {width:.1f} m x {height:.1f} m (median tile)")
    print(f"root    : {root}")
    print(f"{'modality':<12}{'listed':>8}{'present':>9}  null fraction (mean)")
    for m in mods:
        paths = df[f"{m}_TILE"].dropna()
        present = sum(os.path.exists(os.path.join(root, p)) for p in paths)
        nf = df.get(f"{m}_FRACTION_NULL")
        nf_text = "n/a" if nf is None or nf.isna().all() else f"{nf.mean():.4f}"
        print(f"{m:<12}{len(paths):>8}{present:>9}  {nf_text}")
    return df


def validate(catalog):
    """
    Their whitepaper included a lot of caveats about the trust-level of the 
    data, so... :) validate recomputes each tile's corner and center lat/lon 
    from its projected bounds and LTM zone, and compares that with the 
    catalog's own lat/lon columns. Small offsets are ok, but offsets of a few kilometers 
    or more mean a wrong zone definition.
    """
    df = load_catalog(catalog)
    rows, worst, mismatched = [], 0.0, 0
    for _, r in df.iterrows():
        crs, label, _ = bounds_crs(r)
        if crs is None:
            rows.append((r["PRODUCT_ID"], r["LTM_CODE"], label, None, None, None))
            continue
        lon, lat = to_geographic(crs,
                                 [r["BOUNDS_XMIN"], r["BOUNDS_XMAX"], (r["BOUNDS_XMIN"] + r["BOUNDS_XMAX"]) / 2],
                                 [r["BOUNDS_YMAX"], r["BOUNDS_YMIN"], (r["BOUNDS_YMIN"] + r["BOUNDS_YMAX"]) / 2])
        ul = ground_offset_m(lon[0], lat[0], r["UPPER_LEFT_LONGITUDE"], r["UPPER_LEFT_LATITUDE"])
        lr = ground_offset_m(lon[1], lat[1], r["LOWER_RIGHT_LONGITUDE"], r["LOWER_RIGHT_LATITUDE"])
        cc = ground_offset_m(lon[2], lat[2], r["CENTER_LONGITUDE"], r["CENTER_LATITUDE"])
        worst = max(worst, ul, lr, cc)
        mismatched += label != r["LTM_CODE"]
        rows.append((r["PRODUCT_ID"], r["LTM_CODE"], label, ul, lr, cc))
    print(f"{'product':<16}{'LTM_CODE':<10}{'bounds in':<11}{'UL off (m)':>11}{'LR off (m)':>11}{'center (m)':>11}")
    for pid, code, label, ul, lr, cc in rows:
        flag = "  <- differs" if label != code else ""
        if ul is None:
            print(f"{pid:<16}{code:<10}{'polar cap: not checked'}")
        else:
            print(f"{pid:<16}{code:<10}{label:<11}{ul:>11.2f}{lr:>11.2f}{cc:>11.2f}{flag}")
    print(f"worst offset: {worst:.2f} m; tiles whose bounds are in a zone other "
          f"than LTM_CODE: {mismatched}")
    return worst


def footprints(catalog, out_dir, product_ids=None, zones=None, bbox=None, split=None):
    """Write tile outlines as GeoJSON (lunar lon/lat) and KML for CMS."""
    df = select_rows(load_catalog(catalog), product_ids, zones, bbox, split)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{track_name(catalog)}_footprints")
    features, placemarks = [], []
    attrs = [c for c in PROVENANCE_COLUMNS + ["CENTER_LATITUDE", "CENTER_LONGITUDE"] if c in df.columns]
    for _, r in df.iterrows():
        ring, how = footprint_ring(r)
        if ring is None:
            print(f"warning: no footprint for {r['PRODUCT_ID']} ({r['LTM_CODE']})", file=sys.stderr)
            continue
        props = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in attrs}
        props["FOOTPRINT_SOURCE"] = how
        features.append({"type": "Feature", "properties": props,
                         "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}})
        coords = " ".join(f"{lon:.8f},{lat:.8f},0" for lon, lat in ring)
        desc = "".join(f"<b>{escape(k)}</b>: {escape(str(v))}<br/>" for k, v in props.items())
        name = f"{r['PRODUCT_ID']} r{r.get('ROW', '')} c{r.get('COL', '')}"
        placemarks.append(
            f"<Placemark><name>{escape(name)}</name><description><![CDATA[{desc}]]></description>"
            f"<styleUrl>#tile</styleUrl><Polygon><outerBoundaryIs><LinearRing><coordinates>"
            f"{coords}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>")
    gj = {"type": "FeatureCollection",
          "crs": {"type": "name", "properties": {"name": GEOGRAPHIC_MOON}},
          "features": features}
    with open(stem + ".geojson", "w") as f:
        json.dump(gj, f, indent=1)
    kml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           f"<name>{escape(track_name(catalog))} SomBench tile footprints</name>"
           '<Style id="tile"><LineStyle><color>ff2b8ae0</color><width>2</width></LineStyle>'
           '<PolyStyle><color>402b8ae0</color></PolyStyle></Style>'
           + "".join(placemarks) + "</Document></kml>\n")
    with open(stem + ".kml", "w") as f:
        f.write(kml)
    print(f"{len(features)} footprints -> {stem}.geojson, {stem}.kml")
    return stem + ".geojson", stem + ".kml"


def fetch(catalog, root=None, modalities=None, base_url=None, include_metadata=False,
          product_ids=None, zones=None, bbox=None, split=None, timeout=120):
    """
    Download the tile files listed in the catalog into root, preserving the
    catalog's relative paths. The default source is the Hugging Face sample
    (which holds only a handful of modalities); pass base_url for another copy, for
    example an HTTPS endpoint for s3://nasa-lunar-fm-bench/ plus the track.
    """
    df = select_rows(load_catalog(catalog), product_ids, zones, bbox, split)
    root = root or default_root(catalog)
    base = (base_url or f"{HF_BASE}/{track_name(catalog)}").rstrip("/")
    cols = [f"{m}_TILE" for m in resolve_modalities(df, modalities)]
    if include_metadata and "METADATA_TILE" in df.columns:
        cols.append("METADATA_TILE")
    ok = skipped = failed = 0
    for col in cols:
        for rel in df[col].dropna():
            dst = os.path.join(root, rel)
            if os.path.exists(dst):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            url = f"{base}/{rel}"
            try:
                with urllib.request.urlopen(url, timeout=timeout) as resp, open(dst + ".part", "wb") as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                os.replace(dst + ".part", dst)
                ok += 1
                print(f"fetched {rel}")
            except Exception as exc:  # report and continue with the next file
                failed += 1
                if os.path.exists(dst + ".part"):
                    os.remove(dst + ".part")
                print(f"failed  {rel}: {exc}", file=sys.stderr)
    print(f"downloaded {ok}, already present {skipped}, failed {failed}")
    return failed == 0


# ---------------------------------------------------------------------------
# Reading and writing tiles
# ---------------------------------------------------------------------------
# Step C. Load netCDF pixels, coordinate vectors, and CRS.
def read_tile(path):
    """Return (array[bands, rows, cols], transform, rasterio CRS, band_names)."""
    import hdf5plugin  # noqa: F401  registers the Bitshuffle/LZ4 HDF5 filter
    import xarray as xr
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    with xr.open_dataset(path, engine="h5netcdf") as ds:
        x = ds["x"].values.astype(np.float64)
        y = ds["y"].values.astype(np.float64)
        if x.size < 2 or y.size < 2:
            raise ValueError(f"{path}: tile smaller than 2 x 2 pixels")

        data_vars = [v for v in ds.data_vars if ds[v].dims[-2:] == ("y", "x")]
        if not data_vars:
            raise ValueError(f"{path}: no (y, x) data variables found")

        # Band order follows the band_names attribute when it names variables.
        names = [n.strip() for n in str(ds.attrs.get("band_names", "")).split(",") if n.strip()]
        ordered = [n for n in names if n in data_vars] or data_vars

        bands, band_names = [], []
        for v in ordered:
            arr = ds[v].values
            if arr.ndim == 3:  # a band dimension inside one variable
                bands.extend(arr)
                band_names.extend(f"{v}_{i + 1}" for i in range(arr.shape[0]))
            else:
                bands.append(arr)
                band_names.append(v)
        if len(band_names) == len(names) and len(names) > len(ordered):
            band_names = names
        data = np.stack(bands).astype(np.float32)

        # Pixel size from the coordinate spacing, checked against the attributes.
        dx = float(np.median(np.diff(x)))
        dy = float(np.median(np.diff(y)))
        for key, step in (("pix_res_x", dx), ("pix_res_y", dy)):
            if key in ds.attrs and not math.isclose(abs(step), abs(float(ds.attrs[key])), rel_tol=1e-3):
                print(f"warning: {path}: {key}={ds.attrs[key]} but coordinate spacing is {step}",
                      file=sys.stderr)
        crs = CRS.from_wkt(ds.attrs["crs"])

    # GeoTIFFs are written north-up: rows run from max y down to min y.
    if dy > 0:
        data, y = data[:, ::-1, :], y[::-1]
    if dx < 0:
        data, x = data[:, :, ::-1], x[::-1]
    res_x, res_y = abs(dx), abs(dy)

    # Coordinates are pixel centers; the GeoTIFF origin is the outer corner.
    transform = from_origin(x[0] - res_x / 2.0, y[0] + res_y / 2.0, res_x, res_y)
    return data, transform, crs, band_names


def aspect_to_degrees(data, band_names):
    """Collapse a sine/cosine aspect pair into one band of degrees in [0, 360)."""
    lower = [n.lower() for n in band_names]
    try:
        i_sin = next(i for i, n in enumerate(lower) if "sin" in n)
        i_cos = next(i for i, n in enumerate(lower) if "cos" in n)
    except StopIteration:
        print("warning: aspect bands not named sin/cos; left unchanged", file=sys.stderr)
        return data, band_names
    deg = (np.degrees(np.arctan2(data[i_sin], data[i_cos])) + 360.0) % 360.0
    return deg[np.newaxis].astype(np.float32), ["aspect_degrees"]


def write_geotiff(path, data, transform, crs, band_names=None, tags=None, nodata=np.nan):
    import rasterio
    profile = dict(driver="GTiff", height=data.shape[1], width=data.shape[2],
                   count=data.shape[0], dtype="float32", crs=crs,
                   transform=transform, nodata=nodata, compress="deflate",
                   predictor=3, tiled=data.shape[1] >= 256 and data.shape[2] >= 256)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for i, name in enumerate(band_names or [], start=1):
            if i <= data.shape[0]:
                dst.set_band_description(i, name)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})


def check_bounds(transform, shape, row, path):
    """Warn when a tile's own grid disagrees with the catalog bounds by > 1 pixel."""
    xmin, ymax = transform.c, transform.f
    xmax, ymin = xmin + transform.a * shape[2], ymax + transform.e * shape[1]
    tol = max(abs(transform.a), abs(transform.e))
    diffs = [abs(xmin - row["BOUNDS_XMIN"]), abs(xmax - row["BOUNDS_XMAX"]),
             abs(ymin - row["BOUNDS_YMIN"]), abs(ymax - row["BOUNDS_YMAX"])]
    if max(diffs) > tol:
        print(f"warning: {path}: grid differs from catalog bounds by {max(diffs):.2f} m",
              file=sys.stderr)
    return max(diffs)


def convert_tile(nc_path, tif_path, aspect_degrees=False, tags=None):
    data, transform, crs, names = read_tile(nc_path)
    if aspect_degrees and "aspect" in os.path.basename(os.path.dirname(nc_path)).lower():
        data, names = aspect_to_degrees(data, names)
    write_geotiff(tif_path, data, transform, crs, names, tags)
    return tif_path, data, transform


def row_tags(row, modality, rel):
    tags = {c: row[c] for c in PROVENANCE_COLUMNS if c in row.index}
    tags.update(SOURCE="SomBench", MODALITY=modality, SOURCE_FILE=rel)
    return tags


# ---------------------------------------------------------------------------
# Catalog-driven conversion and mosaicking
# ---------------------------------------------------------------------------
def convert(catalog, out_dir, root=None, modalities=None, product_ids=None, zones=None,
            bbox=None, split=None, aspect_degrees=False):
    """One GeoTIFF per selected tile and modality, in the tile's own projection."""
    df = select_rows(load_catalog(catalog), product_ids, zones, bbox, split)
    root = root or default_root(catalog)
    written, missing = [], []
    for m in resolve_modalities(df, modalities):
        col = f"{m}_TILE"
        for _, r in df[df[col].notna()].iterrows():
            rel = r[col]
            nc = os.path.join(root, rel)
            if not os.path.exists(nc):
                missing.append(rel)
                continue
            tif = os.path.join(out_dir, os.path.splitext(rel)[0] + ".tif")
            os.makedirs(os.path.dirname(tif), exist_ok=True)
            _, data, transform = convert_tile(nc, tif, aspect_degrees, row_tags(r, m, rel))
            check_bounds(transform, data.shape, r, nc)
            written.append(tif)
    print(f"converted {len(written)} tiles into {out_dir}")
    if missing:
        print(f"{len(missing)} listed tile files not found under {root}; "
              f"run the fetch mode first (first missing: {missing[0]})", file=sys.stderr)
    return written, missing


def mosaic(catalog, out_dir, root=None, modalities=None, product_ids=None, zones=None,
           bbox=None, split=None, method="first", aspect_degrees=False):
    """
    Convert the selected tiles and mosaic them, one GeoTIFF per modality and
    projection. Tiles are grouped by the CRS in their own files, not by
    LTM_CODE, because a tile's grid can be in a neighboring zone's projection
    (see bounds_crs). Tiles in different projections cannot be merged without
    reprojection; use the warp mode afterwards if one geographic product is
    needed.
    
    This is a simple algorithm for SomBench->CMS validation, and will be replaced 
    by the AI mosaicking approach in (under-development) automated data-ingest pipeline

    Note: method="first" simply keeps the first valid observation per pixel.
    """
    import rasterio
    from rasterio.merge import merge

    df = select_rows(load_catalog(catalog), product_ids, zones, bbox, split)
    root = root or default_root(catalog)
    outputs = []
    for m in resolve_modalities(df, modalities):
        col = f"{m}_TILE"
        groups = {}  # CRS WKT -> (label, [tif paths], band names)
        for _, r in df[df[col].notna()].iterrows():
            nc = os.path.join(root, r[col])
            if not os.path.exists(nc):
                print(f"skipping missing {r[col]}", file=sys.stderr)
                continue
            tif = os.path.join(out_dir, "_tiles", os.path.splitext(r[col])[0] + ".tif")
            os.makedirs(os.path.dirname(tif), exist_ok=True)
            _, data, transform = convert_tile(nc, tif, aspect_degrees, row_tags(r, m, r[col]))
            check_bounds(transform, data.shape, r, nc)
            with rasterio.open(tif) as s:
                key, names = s.crs.to_wkt(), list(s.descriptions)
            if key not in groups:
                label = bounds_crs(r)[1]
                if any(g[0] == label for g in groups.values()):
                    label = f"{label}_{len(groups) + 1}"
                groups[key] = (label, [], names)
            groups[key][1].append(tif)
        for label, tifs, names in groups.values():
            zone = label
            sources = [rasterio.open(t) for t in tifs]
            try:
                arr, transform = merge(sources, method=method, nodata=np.nan)
                crs = sources[0].crs
            finally:
                for s in sources:
                    s.close()
            out = os.path.join(out_dir, f"{m.lower()}_{zone}.tif")
            write_geotiff(out, arr.astype(np.float32), transform, crs, names,
                          {"SOURCE": "SomBench", "MODALITY": m, "LTM_CODE": zone,
                           "TILE_COUNT": len(tifs)})
            print(f"{m} {zone}: {len(tifs)} tiles -> {out}")
            outputs.append(out)
    if not outputs:
        print("no tile files found to mosaic; run the fetch mode first", file=sys.stderr)
    return outputs


# ---------------------------------------------------------------------------
# Reprojection to a lunar geographic CRS
# ---------------------------------------------------------------------------
def warp(src_path, dst_path, dst_crs=GEOGRAPHIC_MOON, categorical=False):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    resampling = Resampling.nearest if categorical else Resampling.bilinear
    with rasterio.open(src_path) as src:
        dst_crs = CRS.from_user_input(dst_crs)
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds)
        profile = src.profile.copy()
        profile.update(crs=dst_crs, transform=transform, width=width,
                       height=height, nodata=np.nan,
                       tiled=width >= 256 and height >= 256)
        with rasterio.open(dst_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                reproject(source=rasterio.band(src, b),
                          destination=rasterio.band(dst, b),
                          src_transform=src.transform, src_crs=src.crs,
                          dst_transform=transform, dst_crs=dst_crs,
                          src_nodata=np.nan, dst_nodata=np.nan,
                          resampling=resampling)
                dst.set_band_description(b, src.descriptions[b - 1] or f"band_{b}")
            dst.update_tags(**src.tags())
    print(f"warped {src_path} -> {dst_path} ({dst_crs.to_string()})")
    return dst_path


# EK (11/20/26): Validate a CMS-compatible RGB preview and report GDAL/Rasterio facts.
def validate_preview(dst_path, west, south, east, north, tol=1e-9):
    import rasterio

    with rasterio.open(dst_path) as dst:
        if dst.count != 3:
            raise ValueError(f"{dst_path}: expected 3 bands, found {dst.count}")
        if dst.dtypes != ("uint8", "uint8", "uint8"):
            raise ValueError(f"{dst_path}: expected uint8 RGB, found {dst.dtypes}")
        if dst.crs is None or not dst.crs.is_geographic:
            raise ValueError(f"{dst_path}: expected a geographic CRS")
        if dst.crs.to_epsg() != 4326:
            raise ValueError(f"{dst_path}: expected EPSG:4326, found {dst.crs}")
        if dst.transform.b != 0 or dst.transform.d != 0:
            raise ValueError(f"{dst_path}: geotransform is rotated")
        if dst.transform.e >= 0:
            raise ValueError(f"{dst_path}: geotransform is not north-up")

        actual = dst.bounds
        expected = (west, south, east, north)
        actual_tuple = (actual.left, actual.bottom, actual.right, actual.top)
        if max(abs(a - b) for a, b in zip(actual_tuple, expected)) > tol:
            raise ValueError(
                f"{dst_path}: bounds {actual_tuple} do not match sector {expected}")

        rgb = dst.read()
        if not np.any(rgb):
            raise ValueError(f"{dst_path}: no rendered nonzero pixel")
        if dst.nodata not in (0, None):
            raise ValueError(f"{dst_path}: unexpected nodata value {dst.nodata}")

        print("Rasterio preview validation:")
        print(f"  CRS: {dst.crs}")
        print(f"  EPSG: {dst.crs.to_epsg()}")
        print(f"  Size: {dst.width} x {dst.height}")
        print(f"  Bounds: left={actual.left:.12f}, bottom={actual.bottom:.12f}, "
              f"right={actual.right:.12f}, top={actual.top:.12f}")
        print(f"  Dtype/count/nodata: {dst.dtypes[0]} / {dst.count} / {dst.nodata}")
        print(f"  Compression: {dst.profile.get('compress')}")
        print(f"  Layout: {dst.profile.get('tiled')}; "
              f"block={dst.profile.get('blockxsize')}x{dst.profile.get('blockysize')}")
        print(f"  Overviews: {dst.overviews(1)}")
        print(f"  Geotransform: {dst.transform}")

    import shutil
    import subprocess
    gdalinfo = shutil.which("gdalinfo")
    if gdalinfo:
        subprocess.run([gdalinfo, dst_path], check=True)
    else:
        print("  GDAL gdalinfo: unavailable on PATH; Rasterio validation used.")
    return True


# EK (11/20/26): Create a display-only RGB preview without changing scientific source values.
# Implements Steps C, D, and E of the SomBench ingestion flow.
def create_display_preview(src_path, dst_path, low_percentile=2.0,
                           high_percentile=98.0, sector=None, self_test=False,
                           metadata_tags=None):
    """Write a CMS-compatible RGB 8-bit EPSG:4326 preview and matching PNG."""
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.transform import Affine
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.crs import CRS
    from rasterio.enums import Resampling as OverviewResampling

    if not (math.isfinite(low_percentile) and math.isfinite(high_percentile)
            and 0.0 <= low_percentile < high_percentile <= 100.0):
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    if os.path.abspath(src_path) == os.path.abspath(dst_path):
        raise ValueError("preview destination must differ from the source file")

    try:
        # Step C. Read source pixels and embedded spatial metadata.
        with rasterio.open(src_path) as src:
            if src.count != 1:
                raise ValueError(f"{src_path}: display preview requires exactly one raster band")

            masked = src.read(1, masked=True)
            values = np.asarray(masked.data, dtype=np.float64)
            valid = ~np.ma.getmaskarray(masked) & np.isfinite(values)
            if not valid.any():
                raise ValueError(f"{src_path}: no valid pixels to stretch")

            # Step D. Apply the configured low/high percentile contrast stretch.
            low, high = np.percentile(values[valid], [low_percentile, high_percentile])
            if not high > low:
                raise ValueError(f"{src_path}: selected percentile range has no contrast")

            gray = np.zeros(values.shape, dtype=np.uint8)
            scaled = np.clip((values[valid] - low) / (high - low), 0.0, 1.0)
            gray[valid] = (np.rint(scaled * 254.0).astype(np.uint8) + np.uint8(1))

            dst_crs = CRS.from_epsg(4326)
            if sector is not None:
                left, bottom, right, top = sector
            elif src.crs is not None and src.crs.is_geographic:
                left, bottom, right, top = (
                    src.bounds.left, src.bounds.bottom,
                    src.bounds.right, src.bounds.top)
            else:
                left, bottom, right, top = transform_bounds(
                    src.crs, dst_crs, *src.bounds, densify_pts=101)
            if not (right > left and top > bottom):
                raise ValueError(f"{src_path}: transformed preview sector is empty")

            width, height = src.width, src.height
            pixel_width = (right - left) / width
            pixel_height = (top - bottom) / height
            dst_transform = Affine(pixel_width, 0.0, left,
                                   0.0, -pixel_height, top)

            gray_target = np.zeros((height, width), dtype=np.uint8)
            if src.crs is not None and src.crs.is_geographic:
                src_bounds = (src.bounds.left, src.bounds.bottom,
                              src.bounds.right, src.bounds.top)
                dst_bounds = (left, bottom, right, top)
                if max(abs(a - b) for a, b in zip(src_bounds, dst_bounds)) > 1e-9:
                    raise ValueError(
                        f"{src_path}: geographic source bounds do not match the requested "
                        f"EPSG:4326 sector")
                gray_target[:] = gray
            else:
                reproject(
                    source=gray,
                    destination=gray_target,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    src_nodata=0,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
            rgb = np.repeat(gray_target[np.newaxis, :, :], 3, axis=0)

            # Step E. Write the georeferenced preview and attach its metadata tags.
            os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
            # EK (11/24/26): Preserve nodata=0 only when the source explicitly defines zero as missing.
            profile = dict(
                driver="GTiff", height=height, width=width, count=3, dtype="uint8",
                crs=dst_crs, transform=dst_transform,
                nodata=0 if src.nodata == 0 else None,
                compress="deflate", predictor=2, tiled=True,
                blockxsize=256, blockysize=256, photometric="RGB",
            )
            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(rgb)
                dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                for band_number, name in enumerate(("red", "green", "blue"), start=1):
                    dst.set_band_description(band_number, name)
                tags = src.tags()
                tags.update(
                    SOURCE="SomBench",
                    PREVIEW_TYPE="CMS_RGB",
                    CRS_TARGET="EPSG:4326",
                    DISPLAY_STRETCH="linear_percentile",
                    DISPLAY_LOW_PERCENTILE=str(low_percentile),
                    DISPLAY_HIGH_PERCENTILE=str(high_percentile),
                    STRETCH_LOW_VALUE=str(float(low)),
                    STRETCH_HIGH_VALUE=str(float(high)),
                    PREVIEW_OF=os.path.basename(src_path),
                )
                if metadata_tags:
                    tags.update({str(k): str(v) for k, v in metadata_tags.items()})
                dst.update_tags(**tags)
                # EK (11/24/26): Build only overview levels supported by the preview dimensions.
                overview_levels = [level for level in (2, 4, 8)
                                   if min(width, height) >= level * 2]
                if overview_levels:
                    dst.build_overviews(overview_levels, OverviewResampling.nearest)
                dst.update_tags(ns="rio_overview", resampling="nearest")

        validate_preview(dst_path, left, bottom, right, top)

        png_path = os.path.splitext(dst_path)[0] + ".png"
        png_profile = dict(driver="PNG", height=height, width=width,
                           count=3, dtype="uint8")
        with rasterio.open(png_path, "w", **png_profile) as png:
            png.write(rgb)
            png.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            for band_number, name in enumerate(("red", "green", "blue"), start=1):
                png.set_band_description(band_number, name)

        # EK (11/24/26): Validate every preview pair, not only when self-test is requested.
        with rasterio.open(dst_path) as tiff, rasterio.open(png_path) as png:
            tiff_rgb = tiff.read()
            png_rgb = png.read()
            if tiff_rgb.shape != png_rgb.shape:
                raise ValueError(
                    f"preview pixel coverage differs: TIFF {tiff_rgb.shape}, "
                    f"PNG {png_rgb.shape}")
            if not np.array_equal(tiff_rgb, png_rgb):
                raise ValueError("preview TIFF and PNG samples differ")
            if self_test:
                print("Preview/PNG self-test: PASS")
                print(f"  Identical RGB arrays: {tiff_rgb.shape}")
                print(f"  TIFF bounds: {tiff.bounds}")
                print(f"  PNG coverage: {png.width} x {png.height}; "
                      f"matching TIFF sector {left:.12f},{bottom:.12f},"
                      f"{right:.12f},{top:.12f}")

        print(f"display preview -> {dst_path} (EPSG:4326 RGB uint8, "
              f"bounds {left:.12f},{bottom:.12f},{right:.12f},{top:.12f}; "
              f"stretch values {low:.6g} to {high:.6g})")
        print(f"matching PNG -> {png_path}")
        return dst_path
    except Exception as exc:
        print(f"warning: TIFF compatibility preview conversion failed: {exc}", file=sys.stderr)
        print("PNG/KML display paths should remain usable; no science raster was changed.",
              file=sys.stderr)
        return None


# EK (11/24/26): Discover SomBench tiles recursively for CMS batch conversion.
def discover_sombench_tiles(input_dir):
    input_dir = os.path.abspath(input_dir)
    if not os.path.isdir(input_dir):
        raise ValueError(f"input directory does not exist: {input_dir}")
    supported = (".nc", ".nc4", ".h5", ".hdf5", ".tif", ".tiff")
    discovered = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git"}]
        for name in sorted(files):
            lower = name.lower()
            path = os.path.join(root, name)
            if lower.endswith(supported) and "_lunar_geographic_preview" not in lower:
                if lower.endswith((".png", ".jpg", ".jpeg")):
                    continue
                discovered.append(path)
    return discovered


# EK (11/24/26): Parse SomBench product, row, and column identifiers from tile names.
def parse_tile_identifier(path):
    name = os.path.splitext(os.path.basename(path))[0]
    match = re.search(r"(M[^_]+)_r([^_]+)_c([^_.]+)", name, re.IGNORECASE)
    if match:
        product, row, col = match.group(1), match.group(2), match.group(3)
        return product.upper(), row, col
    match = re.search(r"M[^_]+", name, re.IGNORECASE)
    return (match.group(0).upper() if match else "UNKNOWN", "UNKNOWN", "UNKNOWN")


def preview_metadata(path, modality=None):
    product, row, col = parse_tile_identifier(path)
    parent = os.path.basename(os.path.dirname(path))
    if modality is None:
        modality = parent if parent.lower() not in {"", ".", "tiles"} else "UNKNOWN"
    missing = [name for name, value in (
        ("PRODUCT_ID", product), ("ROW", row), ("COL", col), ("MODALITY", modality)
    ) if value == "UNKNOWN"]
    if missing:
        print(f"warning: {path}: missing source metadata: {', '.join(missing)}",
              file=sys.stderr)
    return product, row, col, modality


# EK (11/24/26): Write optional KML ground overlay for a CMS display preview.
def write_preview_kml(preview_tif, preview_png, left, bottom, right, top,
                      product, row, col, modality):
    stem = os.path.splitext(preview_tif)[0]
    if stem.endswith("_lunar_geographic_preview"):
        stem = stem[:-len("_lunar_geographic_preview")]
    kml_path = stem + "_lunar_geographic_ground_overlay.kml"
    name = f"M{product.lstrip('M')}_r{row}_c{col}_lunar_geographic_preview"
    png_name = os.path.basename(preview_png)
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><GroundOverlay>'
        f'<name>{escape(name)}</name>'
        f'<Icon><href>{escape(png_name)}</href></Icon>'
        f'<LatLonBox><north>{top:.12f}</north><south>{bottom:.12f}</south>'
        f'<east>{right:.12f}</east><west>{left:.12f}</west>'
        '<rotation>0</rotation></LatLonBox>'
        '</GroundOverlay></kml>\n'
    )
    with open(kml_path, "w", encoding="utf-8") as f:
        f.write(kml)
    print(f"KML ground overlay -> {kml_path}")
    return kml_path


# EK (11/24/26): Create a projected/netCDF display preview without routing it through elevation tools.
# Implements Steps D and E of the SomBench ingestion flow.
def create_preview_from_array(src_path, dst_path, data, transform, crs,
                              low_percentile=2.0, high_percentile=98.0,
                              metadata_tags=None):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject, transform_bounds

    if data.ndim == 3:
        data = data[0]
    values = np.asarray(data, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        raise ValueError(f"{src_path}: no valid pixels to stretch")
    
    # Step D. Apply the configured low/high percentile contrast stretch.
    low, high = np.percentile(values[valid], [low_percentile, high_percentile])
    if not high > low:
        raise ValueError(f"{src_path}: selected percentile range has no contrast")

    gray = np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip((values[valid] - low) / (high - low), 0.0, 1.0)
    gray[valid] = np.rint(scaled * 254.0).astype(np.uint8) + np.uint8(1)

    dst_crs = CRS.from_epsg(4326)
    if crs is not None and crs.is_geographic:
        try:
            if crs.to_epsg() == 4326:
                left, bottom, right, top = rasterio.transform.array_bounds(
                    values.shape[0], values.shape[1], transform)
            else:
                left, bottom, right, top = transform_bounds(
                    crs, dst_crs, *rasterio.transform.array_bounds(
                        values.shape[0], values.shape[1], transform),
                    densify_pts=101)
        except Exception:
            left, bottom, right, top = transform_bounds(
                crs, dst_crs, *rasterio.transform.array_bounds(
                    values.shape[0], values.shape[1], transform),
                densify_pts=101)
    else:
        left, bottom, right, top = transform_bounds(
            crs, dst_crs, *rasterio.transform.array_bounds(
                values.shape[0], values.shape[1], transform),
            densify_pts=101)

    width, height = values.shape[1], values.shape[0]
    dst_transform = Affine((right - left) / width, 0.0, left,
                           0.0, -(top - bottom) / height, top)
    gray_target = np.zeros((height, width), dtype=np.uint8)

    if crs is not None and crs.to_epsg() == 4326:
        expected = rasterio.transform.array_bounds(height, width, transform)
        if max(abs(a - b) for a, b in zip(expected, (left, bottom, right, top))) > 1e-9:
            raise ValueError(f"{src_path}: EPSG:4326 source bounds do not match preview sector")
        gray_target[:] = gray
    else:
        reproject(source=gray, destination=gray_target,
                  src_transform=transform, src_crs=crs,
                  dst_transform=dst_transform, dst_crs=dst_crs,
                  src_nodata=0, dst_nodata=0,
                  resampling=Resampling.nearest)

    rgb = np.repeat(gray_target[np.newaxis, :, :], 3, axis=0)
    
    # Step E. Write the georeferenced preview and attach its metadata tags.
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    profile = dict(driver="GTiff", height=height, width=width, count=3,
                   dtype="uint8", crs=dst_crs, transform=dst_transform,
                   nodata=None, compress="deflate", predictor=2, tiled=True,
                   blockxsize=256, blockysize=256, photometric="RGB")
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(rgb)
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        for band_number, name in enumerate(("red", "green", "blue"), start=1):
            dst.set_band_description(band_number, name)
        tags = dict(metadata_tags or {})
        tags.update(SOURCE="SomBench", SOURCE_FILE=os.path.basename(src_path),
                    PREVIEW_TYPE="CMS_RGB", CRS_TARGET="EPSG:4326",
                    DISPLAY_STRETCH="linear_percentile",
                    DISPLAY_LOW_PERCENTILE=str(low_percentile),
                    DISPLAY_HIGH_PERCENTILE=str(high_percentile),
                    STRETCH_LOW_VALUE=str(float(low)),
                    STRETCH_HIGH_VALUE=str(float(high)),
                    PREVIEW_OF=os.path.basename(src_path))
        dst.update_tags(**tags)
        overview_levels = [level for level in (2, 4, 8)
                           if min(width, height) >= level * 2]
        if overview_levels:
            dst.build_overviews(overview_levels, Resampling.nearest)
        dst.update_tags(ns="rio_overview", resampling="nearest")

    png_path = os.path.splitext(dst_path)[0] + ".png"
    with rasterio.open(png_path, "w", driver="PNG", height=height, width=width,
                        count=3, dtype="uint8") as png:
        png.write(rgb)
        png.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)

    validate_preview(dst_path, left, bottom, right, top)
    with rasterio.open(dst_path) as tiff, rasterio.open(png_path) as png:
        if tiff.width != png.width or tiff.height != png.height:
            raise ValueError("preview TIFF and PNG dimensions differ")
        if not np.array_equal(tiff.read(), png.read()):
            raise ValueError("preview TIFF and PNG RGB arrays differ")
    return dst_path, png_path


# EK (11/24/26): Open Windows directory-selection dialogs for interactive batch conversion.
def prompt_batch_directories(input_dir=None, out_dir=None):
    if input_dir and out_dir:
        return os.path.abspath(input_dir), os.path.abspath(out_dir)

    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError(
            "folder-selection dialogs are unavailable; provide input_dir and out_dir "
            "as command arguments") from exc

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if not input_dir:
            input_dir = filedialog.askdirectory(
                parent=root, title="Select the SomBench input tile folder")
        if not out_dir:
            out_dir = filedialog.askdirectory(
                parent=root, title="Select the CMS preview output folder")
    finally:
        root.destroy()

    if not input_dir:
        raise ValueError("SomBench input folder selection was cancelled")
    if not out_dir:
        raise ValueError("CMS preview output folder selection was cancelled")
    return os.path.abspath(input_dir), os.path.abspath(out_dir)


# EK (11/24/26): Batch-discover, preview, and summarize SomBench tiles recursively.
# Implements Steps B-G of the SomBench ingestion flow; main() handles Step A.
def batch_sombench_tiles(input_dir, out_dir, low_percentile=2.0,
                         high_percentile=98.0, write_kml=True):
    import rasterio

    # Step B. Recursively discover supported SomBench tiles beneath the input folder.
    sources = discover_sombench_tiles(input_dir)
    print(f"Batch input: {os.path.abspath(input_dir)}")
    print(f"Total tiles discovered: {len(sources)}")
    # EK (11/24/26): Report an empty batch clearly instead of returning a misleading success.
    if not sources:
        print("  Successfully processed: 0")
        print("  Warnings: 0")
        print("  Failures: 0")
        print("No supported SomBench tile files were found beneath the selected input folder.",
              file=sys.stderr)
        return 0, 0, 0

    identifiers = {}
    warnings = 0
    duplicate_paths = set()
    for path in sources:
        product, row, col, _ = preview_metadata(path)
        key = (product, row, col)
        if "UNKNOWN" in key:
            continue
        if key in identifiers:
            duplicate_paths.update((identifiers[key], path))
            warnings += 1
            print(f"warning: duplicate tile identifier {product}/r{row}/c{col}: "
                  f"{identifiers[key]} and {path}", file=sys.stderr)
        else:
            identifiers[key] = path

    successful = failed = 0
    for index, path in enumerate(sources, start=1):
        product, row, col, modality = preview_metadata(path)
        if "UNKNOWN" in (product, row, col, modality):
            warnings += 1
        print(f"[{index}/{len(sources)}] processing {path}")
        key = (product, row, col)
        try:
            if duplicate_paths and path in duplicate_paths:
                rel = os.path.relpath(path, os.path.abspath(input_dir))
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.dirname(rel))
                destination_dir = os.path.join(out_dir, "_duplicates", safe)
            else:
                destination_dir = out_dir
            os.makedirs(destination_dir, exist_ok=True)
            stem = f"M{product.lstrip('M')}_r{row}_c{col}_lunar_geographic_preview"
            dst = os.path.join(destination_dir, stem + ".tif")

            tags = {
                "SOURCE": "SomBench",
                "SOURCE_FILE": os.path.relpath(path, os.path.abspath(input_dir)).replace("\\", "/"),
                "PRODUCT_ID": product,
                "ROW": row,
                "COL": col,
                "MODALITY": modality,
            }
            lower = path.lower()
            if lower.endswith((".nc", ".nc4", ".h5", ".hdf5")):
                # Step C. Load netCDF pixels, coordinates, and CRS.
                data, transform, crs, names = read_tile(path)
                if data.shape[0] > 1:
                    warnings += 1
                    print(f"warning: {path}: multi-band source; using band 1 "
                          f"({names[0] if names else 'band_1'}) for RGB preview",
                          file=sys.stderr)
                # Step D. Apply percentile contrast stretching.
                # Step E. Write the georeferenced preview and metadata tags.
                dst, png = create_preview_from_array(
                    path, dst, data, transform, crs,
                    low_percentile, high_percentile, tags)
            else:
                # Step C. Read GeoTIFF pixels and embedded spatial metadata.
                # Step D. Apply percentile contrast stretching.
                # Step E. Write the georeferenced preview and metadata tags.
                dst = create_display_preview(
                    path, dst, low_percentile, high_percentile,
                    self_test=True, metadata_tags=tags)
                if dst is None:
                    raise RuntimeError("TIFF preview conversion failed")
                png = os.path.splitext(dst)[0] + ".png"

            successful += 1

            # Step F. Generate a KML ground overlay unless KML output was disabled.
            if write_kml:
                with rasterio.open(dst) as preview:
                    left, bottom, right, top = (preview.bounds.left, preview.bounds.bottom,
                                                preview.bounds.right, preview.bounds.top)
                write_preview_kml(dst, png, left, bottom, right, top,
                                  product, row, col, modality)
        except Exception as exc:
            failed += 1
            print(f"FAIL {path}: {exc}", file=sys.stderr)

    # Step G. Report successful processes, warnings, and failures.
    print("Batch summary:")
    print(f"  Total tiles discovered: {len(sources)}")
    print(f"  Successfully processed: {successful}")
    print(f"  Warnings: {warnings}")
    print(f"  Failures: {failed}")
    return successful, warnings, failed


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def catalog_args(p, out=False, mods=True):
        p.add_argument("catalog", help="SomBench Parquet catalog, e.g. NAC_HighRes.parquet")
        p.add_argument("--root", help="track folder holding the modality subfolders "
                                      "(default: the catalog's folder)")
        if out:
            p.add_argument("--out_dir", required=True)
        if mods:
            p.add_argument("--modalities", nargs="*", default=["all"],
                           help="catalog keys such as NAC DTM_3M ASPECT_3M, or all (default)")
        p.add_argument("--product_ids", nargs="*")
        p.add_argument("--zones", nargs="*", help="LTM_CODE values, e.g. LTM_16N LPS_S")
        p.add_argument("--split", nargs="*", help="DATASET values: train val test")
        p.add_argument("--bbox", nargs=4, type=float, metavar=("LON0", "LAT0", "LON1", "LAT1"))

    p = sub.add_parser("inspect", help="summarize a catalog and check which tile files exist")
    p.add_argument("catalog")
    p.add_argument("--root")

    p = sub.add_parser("validate", help="check catalog bounds against its lat/lon corners")
    p.add_argument("catalog")

    p = sub.add_parser("footprints", help="write tile outlines as GeoJSON and KML")
    catalog_args(p, out=True, mods=False)

    p = sub.add_parser("fetch", help="download the tile files a catalog lists")
    catalog_args(p)
    p.add_argument("--base_url", help=f"default: {HF_BASE}/<track>")
    p.add_argument("--include_metadata", action="store_true")

    for name, help_text in (("convert", "one GeoTIFF per tile and modality"),
                            ("mosaic", "mosaic tiles per modality and zone")):
        p = sub.add_parser(name, help=help_text)
        catalog_args(p, out=True)
        p.add_argument("--aspect_degrees", action="store_true",
                       help="write aspect as one band of degrees instead of sine/cosine")
        if name == "mosaic":
            p.add_argument("--method", default="first", choices=["first", "last", "min", "max"])

    p = sub.add_parser("tile", help="convert one netCDF tile file")
    p.add_argument("nc")
    p.add_argument("tif")
    p.add_argument("--aspect_degrees", action="store_true")

    p = sub.add_parser("warp", help="reproject a GeoTIFF to a lunar geographic CRS")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--crs", default=GEOGRAPHIC_MOON)
    p.add_argument("--categorical", action="store_true",
                   help="nearest-neighbor resampling for class or mask layers")

    # EK (11/20/26): Expose the separate display-preview conversion as a CLI command.
    p = sub.add_parser("preview", help="create an 8-bit contrast-stretched image copy")
    p.add_argument("src", help="source one-band GeoTIFF")
    p.add_argument("dst", help="destination preview GeoTIFF")
    p.add_argument("--percentiles", nargs=2, type=float, default=(2.0, 98.0),
                   metavar=("LOW", "HIGH"),
                   help="stretch range percentiles (default: 2 98)")
    p.add_argument("--sector", nargs=4, type=float, default=None,
                   metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                   help="exact EPSG:4326 output bounds")
    p.add_argument("--self_test", action="store_true",
                   help="compare the output TIFF and matching PNG pixel arrays")

    # EK (11/24/26): Add recursive SomBench batch preview conversion for CMS.
    p = sub.add_parser("batch", help="recursively convert all SomBench tiles to CMS preview pairs")
    p.add_argument("input_dir", nargs="?", default=None,
                   help="SomBench source folder; omit to select it in a dialog")
    p.add_argument("out_dir", nargs="?", default=None,
                   help="CMS preview folder; omit to select it in a dialog")
    p.add_argument("--percentiles", nargs=2, type=float, default=(2.0, 98.0),
                   metavar=("LOW", "HIGH"),
                   help="stretch range percentiles (default: 2 98)")
    p.add_argument("--no_kml", action="store_true",
                   help="do not create KML ground overlays")

    a = ap.parse_args()
    sel = {k: getattr(a, k, None) for k in ("product_ids", "zones", "bbox", "split")}
    if a.cmd == "inspect":
        inspect(a.catalog, a.root)
    elif a.cmd == "validate":
        validate(a.catalog)
    elif a.cmd == "footprints":
        footprints(a.catalog, a.out_dir, **sel)
    elif a.cmd == "fetch":
        sys.exit(0 if fetch(a.catalog, a.root, a.modalities, a.base_url,
                            a.include_metadata, **sel) else 1)
    elif a.cmd == "convert":
        convert(a.catalog, a.out_dir, a.root, a.modalities, aspect_degrees=a.aspect_degrees, **sel)
    elif a.cmd == "mosaic":
        mosaic(a.catalog, a.out_dir, a.root, a.modalities, method=a.method,
               aspect_degrees=a.aspect_degrees, **sel)
    elif a.cmd == "tile":
        convert_tile(a.nc, a.tif, a.aspect_degrees)
        print(f"wrote {a.tif}")
    # EK (11/20/26): Route preview requests to the display-only 8-bit writer.
    elif a.cmd == "preview":
        create_display_preview(a.src, a.dst, *a.percentiles,
                               sector=tuple(a.sector) if a.sector else None,
                               self_test=a.self_test)
    elif a.cmd == "batch":
        # EK (11/24/26): Prompt for omitted folders instead of requiring separate file arguments.
        # Step A. Resolve input/output folders from arguments or selection dialogs.                    
        try:
            input_dir, out_dir = prompt_batch_directories(a.input_dir, a.out_dir)
        except (RuntimeError, ValueError) as exc:
            print(f"Batch cancelled or unavailable: {exc}", file=sys.stderr)
            sys.exit(2)
        successful, warnings, failed = batch_sombench_tiles(
            input_dir, out_dir, *a.percentiles, write_kml=not a.no_kml)
        if failed:
            sys.exit(1)
    elif a.cmd == "warp":
        warp(a.src, a.dst, a.crs, a.categorical or
             os.path.basename(a.src).split("_")[0].lower() in CATEGORICAL)


if __name__ == "__main__":
    main()
