"""A small self-contained HTML report with thumbnails and scores."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

from .metrics import (
    BSCAN_VERDICT_ACCEPTABLE, BSCAN_VERDICT_GOOD, OCTA_VERDICT_ACCEPTABLE,
    OCTA_VERDICT_GOOD, VERDICT_ACCEPTABLE, VERDICT_GOOD,
)

ROW = """<tr>
<td><img src="data:image/jpeg;base64,{thumb}" width="160"></td>
<td>{file}</td><td>{modality}</td><td>{score}</td>
<td class="{verdict}">{verdict}</td>
<td>{key_metrics}</td>
</tr>"""

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Retinal Image QC Report</title>
<style>
body{{font-family:sans-serif;max-width:1000px;margin:2em auto;padding:0 1em}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccc;padding:6px 8px;text-align:left}}
th{{background:#f0f0f0}}
.good{{color:#1a7f37;font-weight:bold}}
.acceptable{{color:#9a6700;font-weight:bold}}
.poor{{color:#cf222e;font-weight:bold}}
</style></head><body>
<h1>Retinal Image QC Report</h1>
<p>{n} image(s) scored. Scores are 0-100; verdict cut-offs depend on the
detected modality (fundus: good &ge;{fg:.0f}, acceptable {fa:.0f}-{fg:.0f},
poor &lt;{fa:.0f}; OCTA: good &ge;{og:.0f}, acceptable {oa:.0f}-{og:.0f},
poor &lt;{oa:.0f}; B-scan: good &ge;{bg:.0f}, acceptable {ba:.0f}-{bg:.0f},
poor &lt;{ba:.0f}).</p>
<table><tr><th>Image</th><th>File</th><th>Modality</th><th>Score</th><th>Verdict</th>
<th>Key metrics</th></tr>
{rows}
</table></body></html>"""


def _thumbnail(path: str) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((320, 320))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


def _key_metrics(r: dict) -> str:
    if r.get("modality") == "bscan" and "bscan_metrics" in r:
        m = r["bscan_metrics"]
        return (f"SNR {m['snr']:.2f} · noise {m['noise']:.1f} · "
                f"layer sharpness {m['layer_sharpness']:.1f} · "
                f"shadow {m['shadow_fraction']:.1%}")
    return (f"sharpness {r['sharpness']} · contrast {r['contrast']} · "
            f"vessels {r['vessel_visibility']} · "
            f"uniformity {r['illumination_uniformity']}")


def write_html_report(results: list[dict], out_path: str) -> None:
    rows = []
    for r in results:
        try:
            thumb = _thumbnail(r["file"])
        except Exception:
            thumb = ""
        rows.append(ROW.format(
            thumb=thumb, file=Path(r["file"]).name,
            modality=r.get("modality", "fundus"), score=r["overall_score"],
            verdict=r["verdict"], key_metrics=_key_metrics(r)))
    Path(out_path).write_text(PAGE.format(
        n=len(results), rows="\n".join(rows),
        fg=VERDICT_GOOD, fa=VERDICT_ACCEPTABLE,
        og=OCTA_VERDICT_GOOD, oa=OCTA_VERDICT_ACCEPTABLE,
        bg=BSCAN_VERDICT_GOOD, ba=BSCAN_VERDICT_ACCEPTABLE))
