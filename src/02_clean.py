"""Step 2 - clean the two earthquake catalogues, merge them, add city exposure.

Every problem found and every row removed is counted and written to
data/clean/cleaning_log.md, so the report can quote exact numbers.
"""
import zipfile
import numpy as np
import pandas as pd
from common import RAW, CLEAN, ALMATY, RADIUS_KM, haversine

log = []
def note(msg):
    print(msg); log.append(f"- {msg}")

# ---------------------------------------------------------------- USGS
u = pd.read_csv(RAW / "usgs_almaty_500km_raw.csv")
note(f"USGS raw: {len(u)} rows, {u.shape[1]} columns")
n = u["mag"].isna().sum(); note(f"USGS: {n} rows have no magnitude -> removed")
u = u[u["mag"].notna()]
n = (u["mag"] <= 0).sum(); note(f"USGS: {n} rows have magnitude <= 0 (placeholder value) -> removed")
u = u[u["mag"] > 0]
n = (u["type"] != "earthquake").sum(); note(f"USGS: {n} non-earthquake events (explosions etc.) -> removed")
u = u[u["type"] == "earthquake"]
u = u.rename(columns={"latitude": "lat", "longitude": "lon", "depth": "depth_km", "magType": "mag_type"})
u["time"] = pd.to_datetime(u["time"], utc=True)
u["mag_type"] = u["mag_type"].str.lower()
n = u["mag_type"].isna().sum(); note(f"USGS: {n} rows have no magnitude type -> kept, labelled 'unknown'")
u["mag_type"] = u["mag_type"].fillna("unknown")
u = u[["id", "time", "lat", "lon", "depth_km", "mag", "mag_type", "place", "nst", "gap", "rms"]]

# ---------------------------------------------------------------- EMSC
e = pd.read_csv(RAW / "emsc_almaty_4.5deg_raw.txt", sep="|")
note(f"EMSC raw: {len(e)} rows, {e.shape[1]} columns")
e = e.rename(columns={"#EventID": "id", "Time": "time", "Latitude": "lat", "Longitude": "lon",
                      "Depth/km": "depth_km", "Magnitude": "mag", "MagType": "mag_type",
                      "Author": "agency", "EventLocationName": "place"})
e["time"] = pd.to_datetime(e["time"], utc=True, format="ISO8601")
n = e["mag"].isna().sum(); note(f"EMSC: {n} rows have no magnitude -> removed")
e = e[e["mag"].notna()]
e["mag_type"] = e["mag_type"].str.lower()
e["place"] = e["place"].str.title()
e = e[["id", "time", "lat", "lon", "depth_km", "mag", "mag_type", "place", "agency"]]

for name, d in (("USGS", u), ("EMSC", e)):
    d["dist_almaty_km"] = haversine(d["lat"], d["lon"], *ALMATY)
n = (e["dist_almaty_km"] > RADIUS_KM).sum()
note(f"EMSC: query was a 4.5 degree circle, wider than 500 km; {n} rows outside 500 km -> removed")
e = e[e["dist_almaty_km"] <= RADIUS_KM].copy()
u = u[u["dist_almaty_km"] <= RADIUS_KM].copy()


FIXED = {0.0, 1.0, 2.0, 10.0, 33.0, 35.0}
for name, d in (("USGS", u), ("EMSC", e)):
    d["depth_fixed"] = d["depth_km"].round(1).isin(FIXED)
    note(f"{name}: {d['depth_fixed'].mean():.0%} of depths are agency default values (0/1/2/10/33/35 km) -> flagged")
    bad = (d["depth_km"] > 100) | (d["depth_km"] < 0)
    note(f"{name}: {bad.sum()} depths outside 0-100 km (impossible for this crustal region) -> depth set to missing")
    d.loc[bad, "depth_km"] = np.nan

u = u.sort_values("time").reset_index(drop=True)
e = e.sort_values("time").reset_index(drop=True)
et = e["time"].values.astype("datetime64[ms]").astype("int64")
ut = u["time"].values.astype("datetime64[ms]").astype("int64")
match = np.full(len(u), -1)
used = set()
for i in range(len(u)):
    lo, hi = np.searchsorted(et, [ut[i] - 30_000, ut[i] + 30_000])
    best, best_d = -1, 100.0
    for j in range(lo, hi):
        if j in used:
            continue
        d = haversine(u.at[i, "lat"], u.at[i, "lon"], e.at[j, "lat"], e.at[j, "lon"])
        if d < best_d:
            best, best_d = j, d
    if best >= 0:
        match[i] = best; used.add(best)
u["emsc_row"] = match
both = u[u["emsc_row"] >= 0].merge(e.add_suffix("_emsc"), left_on="emsc_row", right_index=True)
note(f"Matching: {len(both)} earthquakes appear in both catalogues")

only_u = u[u["emsc_row"] < 0]
only_e = e[~e.index.isin(used)]
note(f"Matching: {len(only_u)} only in USGS, {len(only_e)} only in EMSC")

a = both.assign(source="both", mag_usgs=both["mag"], mag_emsc_=both["mag_emsc"],
                loc_diff_km=haversine(both["lat"], both["lon"], both["lat_emsc"], both["lon_emsc"]))
b = only_u.assign(source="usgs_only", mag_usgs=only_u["mag"], mag_emsc_=np.nan, loc_diff_km=np.nan)
c = only_e.assign(source="emsc_only", mag_usgs=np.nan, mag_emsc_=only_e["mag"], loc_diff_km=np.nan)
cols = ["time", "lat", "lon", "depth_km", "depth_fixed", "mag", "mag_type", "place",
        "dist_almaty_km", "source", "mag_usgs", "mag_emsc_", "loc_diff_km"]
cat = pd.concat([a[cols], b[cols], c[cols]]).rename(columns={"mag_emsc_": "mag_emsc"})
cat = cat.sort_values("time").reset_index(drop=True)
n = cat.duplicated(["time", "lat", "lon"]).sum(); note(f"Unified: {n} exact duplicates -> removed")
cat = cat.drop_duplicates(["time", "lat", "lon"])

cat["mag_family"] = cat["mag_type"].str[:2].replace({"m": "unspecified", "un": "unspecified"})
cat["mag_diff"] = cat["mag_usgs"] - cat["mag_emsc"]
cat["year"] = cat["time"].dt.year
cat["month"] = cat["time"].dt.strftime("%Y-%m")
cat["mag_class"] = pd.cut(cat["mag"], [0, 3, 4, 5, 6, 10], right=False,
                          labels=["<3 micro", "3-3.9 minor", "4-4.9 light", "5-5.9 moderate", "6+ strong"])

names = ["geonameid", "name", "asciiname", "alt", "lat", "lon", "fclass", "fcode", "country", "cc2",
         "adm1", "adm2", "adm3", "adm4", "population", "elev", "dem", "tz", "modified"]
with zipfile.ZipFile(RAW / "geonames_cities5000.zip") as z:
    g = pd.read_csv(z.open("cities5000.txt"), sep="\t", names=names, low_memory=False,
                    quoting=3, keep_default_na=False, na_values=[""])
note(f"GeoNames raw: {len(g)} world cities, {g.shape[1]} columns, no header row")
g["dist_almaty_km"] = haversine(g["lat"], g["lon"], *ALMATY)
g = g[g["dist_almaty_km"] <= RADIUS_KM + 100]
n = (g["population"] <= 0).sum(); note(f"GeoNames: {n} cities in the area have population 0 -> removed")
g = g[g["population"] > 0]
g = g[["geonameid", "asciiname", "country", "lat", "lon", "population", "dist_almaty_km"]].rename(
    columns={"asciiname": "city"}).sort_values("population", ascending=False).reset_index(drop=True)
note(f"GeoNames: {len(g)} cities kept within {RADIUS_KM + 100} km, total population {g['population'].sum():,}")

D = haversine(cat["lat"].values[:, None], cat["lon"].values[:, None], g["lat"].values[None, :], g["lon"].values[None, :])
cat["nearest_city"] = g["city"].values[D.argmin(1)]
cat["nearest_city_km"] = D.min(1).round(1)
cat["pop_within_100km"] = (np.where(D <= 100, g["population"].values[None, :], 0)).sum(1)

for c_ in ("lat", "lon", "dist_almaty_km", "loc_diff_km", "mag_diff"):
    cat[c_] = cat[c_].round(3)
cat.to_csv(CLEAN / "catalog_clean.csv", index=False)
g.to_csv(CLEAN / "cities_clean.csv", index=False)
note(f"Final unified catalogue: {len(cat)} earthquakes, {cat['time'].min():%Y-%m-%d} to {cat['time'].max():%Y-%m-%d}")
(CLEAN / "cleaning_log.md").write_text("# Cleaning log (generated by 02_clean.py)\n\n" + "\n".join(log) + "\n")
