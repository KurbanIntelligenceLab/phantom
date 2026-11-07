#!/usr/bin/env bash
# Diagnostic: which copies of the key libraries do jobs import (project env vs ~/.local)?
set -euo pipefail
source experiments/pr_env.sh
python - <<'PY' > "$OUT"
import site, sys, importlib
print("module,version,path")
print(f"user_site,{site.ENABLE_USER_SITE},{site.getusersitepackages()}")
for m in ("numpy", "scipy", "sklearn", "torch", "torchvision", "transformers", "av", "cv2", "pandas", "spectrum"):
    try:
        mod = importlib.import_module(m)
        print(f"{m},{getattr(mod, '__version__', '?')},{mod.__file__}")
    except Exception as e:
        print(f"{m},ERROR,{type(e).__name__}")
PY
cat "$OUT"
