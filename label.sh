#!/bin/bash
# Labels all delivery clips in priority order. Safe to stop (press q) and re-run: it resumes where you left off.
cd "$(dirname "$0")"
.venv/bin/python scripts/label_events.py --video \
  LGkaEBKG7Sw N3iC16G5e4k Ato_9PMkyIk Wc3Hmiqqd6k NnIy1HX9nEY BSUvvP62K88 7QN4NOEoDUw rR78_hQgoq4 oaBPam7t3Fc \
  ffX8MezX56Y 14kcL_n_CG4 RsnAYW7owMY \
  yLpo5J7WyAU FrARVyykkCU \
  GArfA0-UVgo 7oA2t-PdINc lPdhXdSiBzY URl9QdCwmmc uMMoV-ncHD8 5nOf9ectVSk
