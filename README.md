# Browser version of the app (GitHub Pages)

This branch holds an always-on copy of the Boston gas triage app that runs
entirely in the visitor's browser with [stlite](https://github.com/whitphx/stlite).
There is no server, so it never goes to sleep. The Streamlit Community Cloud app
keeps running from `main` as before.

The Streamlit app reads `segments_scored.geojson` with geopandas, which can't run
in a browser. `build_static.py` reads that file once and writes:

- `data_processed/segments_attrs.csv.gz` and `segments_attrs_dtypes.json`: every
  column except geometry, with its original types
- `data_processed/segment_lines.json.gz`: the simplified street lines for the map
- `app_static.py`: a copy of `app.py` whose two loading functions read those files

The browser copy was checked against the original: identical data, text,
metrics and map.

## After changing the app or the data on main

```bash
python build_static.py /path/to/main/checkout   # needs geopandas
git add -A && git commit -m "Rebuild browser copy" && git push
```
