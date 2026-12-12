# Dew wheel index

The static PEP 503 index is in `public/simple/`; versioned staging indexes are in `public/staging/`. Every link is a
published GitHub release asset, or an upstream release's PyPI file, at its own SHA-256 (`index.py`). GitHub Pages
publishes it (`pages.yml`), and https://pypi.dewml.dev serves it, a Cloudflare Worker in front of Pages.

`pinned.yml` lists the files each Dew main's locks pin of the projects Dew builds a file of (`index.py`'s `MANAGED`);
`index.py stage` writes a release's staging index. The files the former origin served were carried here as release
assets (`verified-sources.json`: each former key, its size and SHA-256, and the asset that holds it), and every file it
listed is listed here or held by PyPI.
