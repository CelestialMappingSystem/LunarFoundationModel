# SomBench-to-CMS Integration

## Setup

Create a Python environment and install the converter dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Batch CMS preview workflow

The [CMS Pipeline - SomBench Tile Ingestion into CMS slides](<./CMS Pipeline - SomBench Tile Ingestion into CMS.pptx>) document the `batch` workflow. It prepares display files for CMS; importing them into CMS remains a manual step.

The batch command follows these steps:

- **A. Select folders:** Pass the SomBench input and CMS preview output folders as arguments, or omit either path to select it in a dialog.
- **B. Discover tiles:** Recursively search for `.nc`, `.nc4`, `.h5`, `.hdf5`, `.tif`, and `.tiff` files.
- **C. Read source data and spatial metadata:** NetCDF/HDF5 inputs provide pixels, coordinates, and CRS; GeoTIFF inputs provide pixels and embedded georeferencing. GeoTIFF sources must have one band. For multi-band netCDF inputs, the batch preview uses band 1 and reports a warning.
- **D. Stretch contrast:** Apply configurable low/high percentiles (default: 2 and 98).
- **E. Write previews:** Create an 8-bit RGB GeoTIFF preview in EPSG:4326 with metadata tags, plus a matching PNG.
- **F. Create KML:** Write KML ground overlays by default; `--no_kml` disables them.
- **G. Summarize:** Report discovered tiles, successful previews, warnings, and failures. Processing continues after individual tile failures, and the command exits with a failure status if any tiles failed.

Run with folder-selection dialogs:

```powershell
python sombench_to_geotiff.py batch
```

Or provide both folders and override the default stretch:

```powershell
python sombench_to_geotiff.py batch "C:\path\to\SomBench" "C:\path\to\CMS_previews" --percentiles 2 98 --no_kml
```

These are display previews, not science-preserving rasters or elevation products. Import the generated RGB GeoTIFF into CMS as imagery; the script does not automate the CMS import interface.

Run the converter with:

```powershell
python sombench_to_geotiff.py --help
```

## Example workflow: NAC test tile

Run these commands from the project folder. Each command includes a short description.

```powershell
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
python sombench_to_geotiff.py warp output_nac\nac\M189321511_r15560_c2424.tif output_nac\nac\M189321511_r15560_c2424_lunar_geographic_test.tif --categorical 

# Make a contrast-stretched display copy; use the original for science data
python sombench_to_geotiff.py preview output_nac\nac\M189321511_r15560_c2424_lunar_geographic_test.tif output_nac\nac\M189321511_r15560_c2424_preview.tif 

# Create a display-only image copy without changing scientific source values.
python "C:\path\to\sombench_to_geotiff.py" preview "C:\path\to\input_lunar_geographic.tif" "C:\path\to\output_cms_preview.tif"
```

## Summary

The local batch preview workflow is implemented, but importing its outputs into CMS and serving them through a remote map service have not been validated end to end. Remaining risks include lunar CRS alignment, conversion quality, raster type (imagery versus terrain elevation), and compatibility between CMS and the chosen map-service protocol.

## What is supported

- The [SomBench dataset card](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-pretraining-data) describes NetCDF tiles aligned to shared tile bounds, with WAC at 100 m/pixel and NAC at 1 m/pixel. Consult the card for current sample availability and track sizes.
- Graham's converter ([sombench_to_geotiff.py](./sombench_to_geotiff.py)) reads tile data and CRS, writes GeoTIFFs, checks bounds, and supports mosaicking and reprojection. Its separate `batch` command creates display-preview GeoTIFF/PNG pairs from netCDF/HDF5 and GeoTIFF tiles, with optional KML overlays. It is explicitly experimental; its outputs are not necessarily COGs.

## Future serving context (not implemented by the batch workflow)

- CMS has WMS client code and separate local raster-import paths. This makes remote imagery and elevation workflows plausible, but does not prove that a particular server or output will work with CMS.
- COG/object storage/dynamic tiling is a plausible architecture. TiTiler's [documentation](https://developmentseed.org/titiler/) describes OGC Tiles/WMTS support and partial OGC Maps support; classic WMS compatibility should be confirmed before choosing it.

## Key caveats

1. Use the actual CRS stored in each tile and verify it against the service and CMS lunar globe. Do not copy CRS identifiers from an architecture diagram without checking definitions and coordinate conventions.
2. A GeoTIFF displayed as imagery is not automatically usable as a terrain elevation model.
3. The `warp` command uses nearest-neighbor resampling automatically when the source filename starts with `geomap_`, `psr_`, or `craters_`. Use `--categorical` to force nearest-neighbor for categorical layers with other filenames; otherwise, the command uses bilinear resampling.
4. Production serving may require COG layout, overviews, resolution-aware rendering, and caching; GeoTIFF compression alone does not establish these.
5. Full-dataset storage is substantial. A small representative pilot is preferable to downloading everything first.

## References

- [SomBench dataset card](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-pretraining-data)
- [NASA–IBM Lunar Foundation Model technical report](https://huggingface.co/nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model/blob/main/NI_LFM_Technical_Report.pdf)
- [TiTiler documentation](https://developmentseed.org/titiler/)
