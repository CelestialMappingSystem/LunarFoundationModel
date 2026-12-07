# SomBench-to-CMS Integration

## Setup

Create a Python environment and install the converter dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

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

Serving selected SomBench products to CMS is feasible in principle, but the proposed workflows are architecture suggestions—not validated end-to-end solutions. The main risks are lunar CRS alignment, conversion quality, raster type (imagery versus terrain elevation), and compatibility between CMS and the chosen map-service protocol.

## What is supported

- The [SomBench dataset card](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-pretraining-data) describes NetCDF tiles aligned to shared tile bounds, with WAC at 100 m/pixel and NAC at 1 m/pixel. Hugging Face hosts a small sample; the full tracks are listed at approximately 38 TB and 1.4 TB on AWS.
- Graham's converter (sombench_to_geotiff.py) reads tile data and CRS, writes GeoTIFFs, checks bounds, and supports mosaicking and reprojection. It is explicitly experimental; its outputs are not necessarily COGs.
- CMS has WMS client code and separate local raster-import paths. This makes remote imagery and elevation workflows plausible, but does not prove that a particular server or output will work with CMS.
- COG/object storage/dynamic tiling is a plausible architecture. TiTiler's [documentation](https://developmentseed.org/titiler/) describes OGC Tiles/WMTS support and partial OGC Maps support; classic WMS compatibility should be confirmed before choosing it.

## Proposed engineering pipeline

1. **Acquire a scoped sample:** Select a few catalog rows and modalities (at minimum one image and one DTM), then fetch only those NetCDF tiles and catalog metadata.
2. **Inspect and validate:** Check tile contents, band names/units, no-data values, CRS WKT, pixel spacing, and projected bounds against catalog corners. Resolve any projection or orientation mismatch before batch processing.
3. **Convert and prepare:** Produce georeferenced GeoTIFFs with correct band descriptions, no-data, and provenance. Reproject only when needed for a common service grid; use nearest-neighbor for categorical layers. If serving at scale, create and validate COGs with useful overviews and tiling.
4. **Publish and serve:** Put validated outputs in storage accessible to the service. Publish imagery as renderable map layers; expose elevation through a path that preserves numeric elevation data. Select a service protocol (WMS, WMTS/OGC Tiles, or both) supported by the chosen server and CMS client.
5. **Connect CMS and verify:** Configure the lunar CRS consistently at every stage, connect CMS to the service, and verify position, scale, rendering, layer visibility, and (for DTM) actual terrain sampling.
6. **Scale deliberately:** Measure conversion time, storage, request latency, and performance at multiple zoom levels. Expand geographic coverage and add caching/resolution levels only after the pilot passes.

## Comparison with the 9-step high-level flowchart that Evan made

The flowchart's **acquire → convert/normalize → ingest** outline is a useful operational frame and broadly agrees with the pipeline above. Its important differences are:

- The flowchart adds a computer-vision stage (crater detection, match-graph construction, point-cloud matching, and transformation estimation). These are not required for basic SomBench tile conversion or CMS display, and are not implemented by the supplied converter. Treat them as a separate optional research/processing branch unless there is a specific image-registration problem to solve.
- It proposes warping/merging frames with radiometric-aware weights and seamless mosaics. The converter's mosaic mode is much simpler (groups by CRS and merges with a selected pixel rule such as first/last/min/max); it does not perform CV registration or radiometric weighting. Validate whether a mosaic is needed: the dataset describes co-registered modalities per tile, but adjacent tiles and overlapping source observations are distinct issues.
- The flowchart says tiles usually do not overlap and stitch edge-to-edge using metadata. That can be a reasonable expected case, but should be checked per selected region using actual bounds; overlapping observations, gaps, and NaNs can change the appropriate mosaic policy.
- Its final “export to CMS” step needs to distinguish display imagery from elevation-model ingestion. A GeoTIFF manifest alone does not establish that CMS will interpret a layer correctly, and the intended WMS/WMTS protocol and lunar CRS must be verified.

## Key caveats

1. Use the actual CRS stored in each tile and verify it against the service and CMS lunar globe. Do not copy CRS identifiers from an architecture diagram without checking definitions and coordinate conventions.
2. A GeoTIFF displayed as imagery is not automatically usable as a terrain elevation model.
3. If categorical layers are reprojected, use nearest-neighbor resampling. Validate the converter's automatic modality detection rather than assuming it selects this correctly.
4. Production serving may require COG layout, overviews, resolution-aware rendering, and caching; GeoTIFF compression alone does not establish these.
5. Full-dataset storage is substantial. A small representative pilot is preferable to downloading everything first.

## Recommended pilot

1. Select one SomBench imagery tile and one DTM tile.
2. Convert them and independently verify CRS, bounds, orientation, no-data handling, and pixel values.
3. Test imagery display in CMS; separately test whether the DTM changes terrain elevation.
4. Test the intended service protocol against CMS (classic WMS versus WMTS/OGC Tiles).
5. Measure storage and response performance before scaling up.

## SomBench to GeoTIFF Converter (`sombench_to_geotiff.py`)

This repository includes a Python script for processing SomBench tiles and preparing them for CMS ingestion.

### Key Features
* **Format Conversion:** Converts SomBench tiles into georeferenced GeoTIFFs with correct band descriptions, no-data values, and metadata (Source, Modality, LTM Code).
* **Footprint Generation:** Extracts bounding coordinates and generates `.geojson` and `.kml` footprints to easily visualize tile extents and coverage.
* **Mosaicking:** Includes a mosaic mode to group tiles by Coordinate Reference System (CRS) and merge them together based on a selected pixel rule, circumventing the need for complex computer vision registration when tiles align using metadata.

### Usage
*(Note: Ensure you have the required Python dependencies installed, such as `rasterio` and `numpy`)*

Run the converter via the command line:
```bash
python sombench_to_geotiff.py <arguments>
```

## References

- [SomBench dataset card](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-pretraining-data)
- [NASA–IBM Lunar Foundation Model technical report](https://huggingface.co/nasa-ibm-ai4science/NASA-IBM-Lunar-Foundation-Model/blob/main/NI_LFM_Technical_Report.pdf)
- [TiTiler documentation](https://developmentseed.org/titiler/)
