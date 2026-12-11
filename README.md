# Retinal Image QC

A fast, dependency-light tool that scores the quality of fundus photographs
and OCT en-face images — before they reach your segmentation or AI model.

It gives every image an **overall score (0–100)** and a verdict
(**good / acceptable / poor**), plus the five metrics behind the score:

| Metric | What it measures |
|---|---|
| Sharpness | Variance of the Laplacian (blur detection) |
| Contrast | Standard deviation of the green channel |
| Vessel visibility | Mean Sobel gradient — how well vessels stand out |
| Illumination uniformity | How evenly light is spread across quadrants |
| Brightness | Distance from the ideal mid-range exposure |

All metrics are computed on the **green channel**, which carries the best
vessel contrast in fundus imaging. Only **NumPy** and **Pillow** are required.

## Install

```bash
pip install retinal-image-qc
# or from source:
pip install .
```

## Use

```bash
# one image
retinal-qc samples/good.png

# a whole folder, with JSON + CSV + an HTML report
retinal-qc data/ --json results.json --csv results.csv --report report.html
```

Example output:

```
  73.0  good       samples/good.png
  34.3  poor       samples/blurry.png
  23.2  poor       samples/dark.png
  24.8  poor       samples/low_contrast.png
```

## Use it in Python

```python
from retinal_qc import assess

result = assess("fundus.png")
print(result["overall_score"], result["verdict"])
```

## Why this exists

Bad images silently poison retinal AI pipelines: a blurry or unevenly lit
fundus photo produces confident-looking but wrong segmentations. Scoring
quality up front lets you re-acquire, exclude, or flag images — and report
exactly how many you excluded and why.

## License

MIT. Contributions welcome.
