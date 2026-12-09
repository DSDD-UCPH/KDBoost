"""Add two supplied vector illustrations above a paper figure without scaling its panels."""

import argparse
from pathlib import Path
import subprocess
import shutil
from io import BytesIO
import matplotlib
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter, Transformation


def compose(base, left, right, output, dpi=600, *, render_png=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pages = [PdfReader(path).pages[0] for path in [base, left, right]]
    panel, gw, neural = pages
    width = float(panel.mediabox.width)
    height = float(panel.mediabox.height)
    margin = 12.0
    gap = 14.0
    header_width = (width - 2 * margin - gap) / 2
    scales = [header_width / float(page.mediabox.width) for page in [gw, neural]]
    header_height = max(
        float(page.mediabox.height) * scale for page, scale in zip([gw, neural], scales)
    )
    # Remove 18 points of the panel figure's unused upper margin, without scaling content.
    header_base = height - 18
    writer = PdfWriter()
    canvas = writer.add_blank_page(width=width, height=header_base + 6 + header_height + 20)
    canvas.merge_page(panel)
    for index, (page, scale, x) in enumerate(
        zip([gw, neural], scales, [margin, margin + header_width + gap])
    ):
        # Shift the neural artwork independently of its fixed panel heading.
        y = header_base + 6 - (10 if index == 1 else 0)
        canvas.merge_transformed_page(page, Transformation().scale(scale).translate(x, y))
    labels = BytesIO()
    overlay = pdf_canvas.Canvas(labels, pagesize=(width, float(canvas.mediabox.height)))
    pdfmetrics.registerFont(
        TTFont(
            "PanelLabel",
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"),
        )
    )
    overlay.setFont("PanelLabel", 8.2)
    for letter, x in [
        ("a  Gravitational Waves", width * 0.09),
        ("b  Spike Trains", margin + header_width + gap),
    ]:
        overlay.drawString(x, header_base + 6 + header_height + 7, letter)
    overlay.save()
    labels.seek(0)
    canvas.merge_page(PdfReader(labels).pages[0])
    writer.add_metadata(
        {
            "/Title": "Gravitational-wave and neural benchmarks",
            "/Subject": "Vector illustrations and benchmark panels at native paper width",
        }
    )
    with output.open("wb") as stream:
        writer.write(stream)
    reread = PdfReader(output)
    if len(reread.pages) != 1 or abs(float(reread.pages[0].mediabox.width) - width) > 1e-8:
        raise RuntimeError("composed page dimensions differ from intended native width")
    # PNG rendering is optional; PDF composition does not require Poppler.
    if render_png:
        if not shutil.which("pdftoppm"):
            raise RuntimeError("PNG conversion requires Poppler's pdftoppm")
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-r",
                str(dpi),
                str(output),
                str(output.with_suffix("")),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    return width, float(canvas.mediabox.height)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--png", action="store_true", help="Also render a PNG using Poppler")
    a = p.parse_args()
    print(compose(a.base, a.left, a.right, a.output, render_png=a.png))


if __name__ == "__main__":
    main()
