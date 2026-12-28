#!/bin/sh
# The GitHub release assets index.py may link, one JSON line each ({tag, name, digest, url}), read with `gh api`:
# every release of the repositories Dew's index serves files from, each release's assets read page by page.
set -eu
for repo in AshishKumar4/jax AshishKumar4/dew AshishKumar4/dew-wheels AshishKumar4/flax AshishKumar4/qwix AshishKumar4/egglog-python AshishKumar4/rime; do
  gh api --paginate "repos/$repo/releases?per_page=100" --jq '.[] | "\(.id) \(.tag_name)"' |
    while read -r id tag; do
      gh api --paginate "repos/$repo/releases/$id/assets?per_page=100" \
        --jq ".[] | {tag: \"$tag\", name, digest, url: .browser_download_url} | tojson"
    done
done
