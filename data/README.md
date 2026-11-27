# data/

Everything in this folder is gitignored except this file and `licenses.yaml`.

```
data/
  licenses.yaml     # registry, tracked in git
  raw/<source_id>/  # untouched downloads + checksums
  interim/          # normalized / analyzed text
  shards/           # packed WordSlot training shards
```

Before downloading a source: add it to `licenses.yaml`, read its license, set `verified: true`
and note who checked it and when. `scripts/fetch.py` refuses unverified sources.
