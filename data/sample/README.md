# Sample datasets

This folder contains lightweight sample CSVs generated from `data/raw` for sharing in git.

Generation policy:
- Source:`new_urls.csv` file from `data/raw`
- Sampling: random sample per file with fixed seed `42`
- Max rows per file: `300`
- Output: same filename under `data/sample`

Reference:
- `sample_manifest.csv` contains original row counts, sample row counts, and columns for each file.
