"""Render the study workflow, temporal evaluation, and sparse-week event example in Figure 1."""

import argparse
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 520, 293
INK = HexColor("#183047")
MUTED = HexColor("#445b6c")
RULE = HexColor("#c6d2d8")
FAINT = HexColor("#e6edf0")
BLUE = HexColor("#245575")
WEIGHT = HexColor("#9b710c")
WEIGHT_FILL = HexColor("#f2ce55")
WEIGHT_PALE = HexColor("#fff3bf")
STEEL = HexColor("#8fa9b9")
PALE = HexColor("#d9e5eb")
RED = HexColor("#a63736")


def draw_workflow(output: Path) -> None:
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, filename in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=True,
                        initialFontName="Vera")
    pdf.setTitle("One-week-ahead forecasts of elevated symptom-reporting activity")
    pdf.setLineCap(1)
    pdf.setLineJoin(1)

    def text(x, y, value, size=8, weight="regular", color=INK, align="left"):
        pdf.setFont("VeraBold" if weight == "bold" else "Vera", size)
        pdf.setFillColor(color)
        draw_text = {"left": pdf.drawString, "center": pdf.drawCentredString,
                     "right": pdf.drawRightString}[align]
        draw_text(x, HEIGHT - y, value)

    def line(x0, y0, x1, y1, color=RULE, width=0.65):
        pdf.setStrokeColor(color)
        pdf.setLineWidth(width)
        pdf.line(x0, HEIGHT - y0, x1, HEIGHT - y1)

    def box(x, y, w, h, fill, stroke=None, width=0.65):
        pdf.setFillColor(fill)
        pdf.setStrokeColor(stroke or fill)
        pdf.setLineWidth(width)
        pdf.rect(x, HEIGHT-y-h, w, h, fill=True, stroke=bool(stroke))

    def circle(x, y, radius, stroke, fill=None, width=0.65):
        pdf.setStrokeColor(stroke)
        pdf.setLineWidth(width)
        if fill:
            pdf.setFillColor(fill)
        pdf.circle(x, HEIGHT-y, radius, fill=bool(fill), stroke=True)

    def arrow(x0, x1, y, color=BLUE):
        line(x0, y, x1, y, color, 1)
        line(x1-3, y-2.4, x1, y, color, 1)
        line(x1-3, y+2.4, x1, y, color, 1)

    def heading(x, y, letter, title):
        text(x, y, letter, 14, "bold")
        text(x+16, y, title, 10.5, "bold")

    def form(x, y):
        box(x-2, y+2, 11.5, 14, white, BLUE)
        box(x+1, y, 11.5, 14, white, BLUE)
        for j, width in enumerate([6.5, 5, 6.5]):
            line(x+3.5, y+4+j*3.2, x+3.5+width, y+4+j*3.2, BLUE, 0.7)

    def weather(x, y):
        circle(x+11.5,y+3,3,BLUE)
        for x0,y0,x1,y1 in [(11.5,-1.6,11.5,-3.2),(15.7,0.7,17,-0.2),
                            (16.4,3,18,3)]:
            line(x+x0,y+y0,x+x1,y+y1,BLUE,0.75)
        path=pdf.beginPath()
        path.moveTo(x+2,HEIGHT-y-10)
        path.curveTo(x-2,HEIGHT-y-10,x-2,HEIGHT-y-5,x+1.8,HEIGHT-y-5)
        path.curveTo(x+3,HEIGHT-y,x+9,HEIGHT-y-1,x+9.5,HEIGHT-y-5)
        path.curveTo(x+14,HEIGHT-y-4,x+16,HEIGHT-y-10,x+12,HEIGHT-y-10)
        path.close()
        pdf.setStrokeColor(BLUE)
        pdf.setLineWidth(0.85)
        pdf.setFillColor(white)
        pdf.drawPath(path, fill=True, stroke=True)
        for dx in (3,7.2,11.4):
            line(x+dx,y+12,x+dx-1.2,y+15,BLUE,0.75)

    # Panel a. Raw inputs, weekly origin history, parallel model comparisons and score.
    heading(6, 15, "a", "Forecasting elevated symptom reporting")
    form(10, 42)
    text(29, 48, "ONM symptom", 8.4, "bold")
    text(29, 59, "reports", 8.4, "bold")
    weather(8, 81)
    text(29, 90, "PRISM weather", 8.0, "bold")
    line(99, 52, 104, 52, MUTED)
    line(99, 88, 104, 88, MUTED)
    line(104, 52, 104, 88, MUTED)
    arrow(104, 131, 70)
    text(118, 56, "ZIP and", 7.0, color=MUTED, align="center")
    text(118, 65.5, "date", 7.0, color=MUTED, align="center")

    text(182, 39, "Weekly CBSA predictors", 8.1, "bold", align="center")
    text(182, 51, "52 weeks · 11 predictors", 7.6, color=MUTED, align="center")
    strip_x, cell_w = 135, 23.5
    for index, name in enumerate(("t−51", "…", "t−1", "t")):
        left=strip_x+index*cell_w
        box(left, 60, cell_w-1, 20, BLUE if index==3 else PALE)
        text(left+(cell_w-1)/2, 73.5, name, 8.2,
             "bold" if index==3 else "regular", white if index==3 else INK, "center")
    origin_x = strip_x + 3*cell_w + (cell_w-1)/2
    line(origin_x, 80, origin_x, 96, WEIGHT, 1)
    text(origin_x-5, 91, "Origin", 7.5, color=MUTED, align="right")
    box(162, 96, 83, 25, WEIGHT_PALE, WEIGHT, 0.7)
    text(203.5, 106, "Forecast weight", 7.7, "bold", INK, "center")
    text(203.5, 116, "Report count (cap 94)", 7.1, color=INK, align="center")

    line(230, 70, 242, 70, MUTED, 0.75)
    line(242, 43, 242, 75, MUTED, 0.75)
    for mid_y in (43, 75):
        arrow(242, 251, mid_y, MUTED)
    for top, title, detail in [(30, "Reference predictions", "Event status / symptom rate"),
                               (62, "6 base models", "Week t / 52-week history"),
                               (94, "4 ensembles", "E0–E3")]:
        box(254, top, 127, 26, HexColor("#f0f5f7"))
        box(254, top, 2.3, 26, STEEL)
        text(262, top+10.5, title, 8.5, "bold")
        text(262, top+21.3, detail, 7.7, color=MUTED)
    line(318, 88.3, 318, 94, BLUE, 0.9)
    line(316.2, 91.5, 318, 94, BLUE, 0.9)
    line(319.8, 91.5, 318, 94, BLUE, 0.9)
    line(385, 43, 389, 43, MUTED)
    line(385, 75, 389, 75, MUTED)
    line(385, 107, 389, 107, MUTED)
    line(389, 43, 389, 107, MUTED)
    arrow(389, 408, 75)
    box(415, 52, 96, 45, white, BLUE, 0.85)
    text(463, 69, "Target week t+1", 8.5, "bold", align="center")
    text(463, 85, "Event score", 9.2, color=BLUE, align="center")

    # The weight connector crosses the panel boundary in a gap in the separator.
    weight_x = 243
    line(5, 133, weight_x-4, 133, RULE, 0.8)
    line(weight_x+4, 133, 514, 133, RULE, 0.8)
    line(249, 143, 249, 287, RULE, 0.65)

    # Panel b. Equal-width calendar years, with training and held-out years on the same axis.
    def yearly_ap(center_x, baseline, year, size, subscript_size):
        ap_width = pdfmetrics.stringWidth("AP", "VeraBold", size)
        year_width = pdfmetrics.stringWidth(str(year), "Vera", subscript_size)
        left = center_x - (ap_width + 0.5 + year_width) / 2
        text(left, baseline, "AP", size, "bold")
        text(left + ap_width + 0.5, baseline + 1.8, str(year), subscript_size)

    held_out_years = (2022, 2023, 2024)
    heading(6, 153, "b", "Expanding-window evaluation")
    x0, step = 42, 39
    row_height, row_pitch = 13, 20
    first_row_y = 185
    line(weight_x, 121, weight_x, first_row_y+2*row_pitch+row_height/2, WEIGHT, 0.85)
    for index in range(5):
        text(x0+(index+0.5)*step, 177, str(2020+index), 7.8, align="center")
    for fold, held_out_year in enumerate(held_out_years):
        y = first_row_y + fold * row_pitch
        text(x0-8, y+row_height/2+2.7, f"Fold {fold+1}", 7.9, color=MUTED, align="right")
        for year in range(2 + fold):
            box(x0+step*year, y, step-1.4, row_height, PALE, STEEL, 0.45)
        test_x = x0 + step * (2 + fold)
        box(test_x, y, step-1.4, row_height, WEIGHT_FILL, WEIGHT, 0.55)
        yearly_ap(test_x+(step-1.4)/2, y+row_height/2+2.3, held_out_year, 7.8, 6.3)
        mid_y = y + row_height/2
        tip_x = test_x + step-1.4
        line(weight_x, mid_y, tip_x, mid_y, WEIGHT, 0.85)
        line(tip_x+3, mid_y-2, tip_x, mid_y, WEIGHT, 0.85)
        line(tip_x+3, mid_y+2, tip_x, mid_y, WEIGHT, 0.85)
    box(8, 253, 9, 6, PALE, STEEL, 0.45)
    text(21, 259, "Base-model training", 7.5)
    box(106, 253, 9, 6, WEIGHT_FILL, WEIGHT, 0.55)
    text(119, 259, "Held-out average precision (AP)", 7.5)
    text(53, 276.5, "Exposure-weighted", 8.3, "bold", BLUE, "center")
    text(53, 287, "AUPRC", 9.0, "bold", BLUE, "center")
    text(107, 282, "=", 9.4, align="center")
    for index, year in enumerate(held_out_years):
        center_x = 134 + 41*index
        yearly_ap(center_x, 274, year, 9.0, 6.6)
        if index < len(held_out_years) - 1:
            text(center_x + 20.5, 274.5, "+", 9.0, align="center")
    line(115, 279.4, 235, 279.4, INK, 0.7)
    text(175, 289, "3", 9.0, align="center")

    # Panel c. The dashed line is a threshold on the observed target-week rate.
    heading(260, 153, "c", "Events in sparse weeks")
    text(276, 168, "0 symptom-positive reports", 8.3, color=MUTED)
    text(277, 182, "Smoothed rate = 0.5/(n + 1)", 7.7)
    baseline, scale = 251, 201
    x_axis, right = 289, 509
    centers = [309, 352, 395, 438, 481]
    for value in (0, 0.1, 0.2):
        y=baseline-scale*value
        text(x_axis-4, y+2.4, f"{value:.1f}", 7.1, color=MUTED, align="right")
        line(x_axis, y, right, y, FAINT if value else STEEL, 0.6)
    threshold=0.25
    ty=baseline-scale*threshold
    for n,cx in enumerate(centers,1):
        rate=0.5/(n+1)
        height=rate*scale
        box(cx-13.3, baseline-height, 26.6, height, RED if rate>=threshold else STEEL)
        if n in (1, 5):
            text(cx, baseline-height-4, f"{rate:.3f}", 7.8, "bold",
                 RED if n==1 else INK, "center")
        text(cx, baseline+11, str(n), 7.8, align="center")
        for index in range(n):
            circle(cx+(index-(n-1)/2)*3.4, baseline+16.5, 1.05, MUTED, white, 0.55)
    pdf.saveState()
    pdf.setDash([2, 2])
    line(x_axis, ty, right, ty, RED, 0.8)
    pdf.restoreState()
    text(right, ty-4, "2023–2024 threshold = 0.25", 7.4, color=RED, align="right")
    text(309, 216, "Event", 7.2, "bold", white, "center")
    text(481, 222, "No event", 7.1, color=MUTED, align="center")
    text(293, 286, "Target-week reports (n)", 8.2)
    line(474, 274, 503, 274, BLUE)
    line(474, 271, 474, 274, BLUE)
    arrow(498, 504, 274)
    text(509, 286, "≥5 reports", 7.7, color=BLUE, align="right")
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output vector PDF")
    draw_workflow(parser.parse_args().output)

