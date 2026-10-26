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
note that all but "tile" and "warp" take the Parquet catalog as input.

  inspect     summarize the catalog and report which tile files are present
  validate    check the catalog's projected bounds against its lat/lon corners
  footprints  write tile outlines as GeoJSON and KML (needs no tile files)
  fetch       download the tile files the catalog lists (needs network access)
  convert     convert every selected tile to its own GeoTIFF
  mosaic      convert the selected tiles and mosaic them per projection zone
  tile        convert one netCDF tile file
  warp        reproject a GeoTIFF to a lunar geographic CRS (IAU_2015:30100)

Requires: numpy, pandas, pyarrow, pyproj, rasterio
Also, for reading tiles : xarray, h5netcdf, hdf5plugin
"""

import argparse
import json
import math
import os
import re
import sys
import urllib.request
from xml.sax.saxutils import escape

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
    else:
        warp(a.src, a.dst, a.crs, a.categorical or
             os.path.basename(a.src).split("_")[0].lower() in CATEGORICAL)


if __name__ == "__main__":
    main()
