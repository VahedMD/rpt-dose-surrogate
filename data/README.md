# Data layout (payloads gitignored)
raw/        downloaded upstream (SNMMI DICOM, TCIA CT) — respect DUAs, do NOT commit/redistribute NC raw.
external/   DosePET subset (CC-BY-NC) — OOD test only.
interim/    voxelized phantoms, activity maps, base MC maps.
processed/  composed training tensors (generated on-the-fly; usually not stored).
manifests/  small JSON/SQLite manifests + seeds (commit these).
Generated synthetic phantoms/dose maps: CC-BY-4.0 at release. Upstream licenses documented in PROTOCOL.md.
