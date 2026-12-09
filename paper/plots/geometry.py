"""Read user-supplied NUTS geometry; no downloads or bundled boundaries."""

from pathlib import Path


def load_nuts2_geometry(source: str | Path, region_ids: set[str]):
    """Read official NUTS-2 polygons and retain the benchmark study regions."""
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError("The GDP map requires geopandas") from exc

    gdf = gpd.read_file(str(source))
    id_col = next(
        (c for c in ("NUTS_ID", "NUTS_ID_", "id", "FID") if c in gdf.columns),
        None,
    )
    if id_col is None:
        raise ValueError("Could not find a NUTS identifier column in the supplied NUTS-2 geometry")

    gdf = gdf.copy()
    gdf["NUTS_ID"] = gdf[id_col].astype(str).str.upper()
    if gdf.crs is not None and str(gdf.crs).upper() not in {"EPSG:4326", "WGS84"}:
        gdf = gdf.to_crs(4326)
    elif gdf.crs is None:
        gdf = gdf.set_crs(4326, allow_override=True)

    gdf = gdf.loc[gdf["NUTS_ID"].isin(region_ids)].copy()
    gdf["country"] = gdf["NUTS_ID"].str[:2]
    return gdf
