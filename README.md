# Dew wheel index

The static PEP 503 index is in `public/simple/`; versioned staging indexes are in `public/staging/`. Each wheel link includes its SHA-256. The index reuses the original GitHub release asset when its size and SHA-256 match the former index. `mirror-items.json` lists only files that need a new release asset.

The mirror workflow fetches those files directly from the old origin, verifies their bytes before upload, refuses to overwrite a different release asset, and reads each asset back anonymously before publishing Pages. Point the production domain at Pages only after clean installations with Dew’s real locks succeed.
