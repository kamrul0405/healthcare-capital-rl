"""Read five reference landmarks from the purple PPO line in Schulman et al., Fig 3.

Usage: python scripts/paper_points.py path/to/1707.06347.pdf
Source https://arxiv.org/pdf/1707.06347 (v2). No upstream PDF is redistributed.
"""
import sys
import csv
import fitz
import numpy as np

with fitz.open(sys.argv[1]) as pdf:
    page = pdf[6]
    assert "InvertedPendulum-v1" in page.get_text()
    paths = page.get_drawings()
    # Top right axes in PDF points. Check the six horizontal grid lines and
    # the vertical lines at the labelled zero and one-million training steps.
    grid = [p["rect"] for p in paths if p["type"] == "s" and p["color"] == (1,1,1)
            and 422 < p["rect"].x0 < 515 and 180 < p["rect"].y0 < 265]
    left, right = sorted(r.x0 for r in grid if r.height > 60 and r.width < 0.01)
    levels = sorted((r.y0 for r in grid if r.width > 90), reverse=True)
    np.testing.assert_allclose(levels, np.linspace(261.714,191.559,6), atol=0.002)
    trace, = [p for p in paths if p["type"]=="s" and p["color"]
              and np.allclose(p["color"],[.505882,.447059,.698039],atol=1e-5)
              and p["rect"].x0 > 420 and p["rect"].y0 < 250 and p["rect"].width > 80]
    assert all(x[0]=="l" for x in trace["items"])
    x,y = np.array([trace["items"][0][1]]+[v[2] for v in trace["items"]]).T
    assert np.all(np.diff(x)>0) and abs(x[0]-left)<.001 and abs(x[-1]-right)<.001
    with open("results/study/figure3_reference.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["step","approximate_plotted_return"])
        for step in (32768,65536,98304,131072,1000000):
            ordinate = np.interp(left+step/1e6*(right-left),x,y)
            w.writerow([step,round((levels[0]-ordinate)*1000/(levels[0]-levels[-1]))])
