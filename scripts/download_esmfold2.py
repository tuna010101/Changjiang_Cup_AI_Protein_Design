#!/usr/bin/env python3
import os, time
from huggingface_hub import snapshot_download

cache_dir = "/root/autodl-tmp/changjiang/cache/mosaic/huggingface"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

for attempt in range(1, 31):
    try:
        print(f"[download_esmfold2] Attempt {attempt}/30...", flush=True)
        path = snapshot_download(
            repo_id="biohub/ESMFold2",
            cache_dir=cache_dir,
            max_workers=4,
            etag_timeout=60,
        )
        print(f"[download_esmfold2] SUCCESS -> {path}", flush=True)
        break
    except Exception as e:
        print(f"[download_esmfold2] Attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(5)
else:
    raise SystemExit(1)
