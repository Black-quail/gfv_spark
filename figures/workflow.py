"""Draw the four stages of the SPARK weekly forecasting study as editable vectors."""

import argparse
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 468, 190
NAVY = HexColor("#142f52")
RED = HexColor("#ac2838")
MUTED = HexColor("#40536b")
RULE = HexColor("#b4c2d0")
PALE = HexColor("#e4edf4")
THRESHOLD_2023 = 0.25


def draw_workflow(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, filename in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdf = canvas.Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=True)
    pdf.setTitle("Daily data sources, area-week predictors, forecast models and evaluation")
    pdf.setLineCap(1)
    pdf.setLineJoin(1)

    def label(x, top, value, size=8.2, *, bold=False, color=NAVY, center=False):
        pdf.setFont("VeraBold" if bold else "Vera", size)
        pdf.setFillColor(color)
        write = pdf.drawCentredString if center else pdf.drawString
        write(x, HEIGHT - top, value)

    def line(x1, y1, x2, y2, color=RULE, width=0.7):
        pdf.setLineWidth(width)
        pdf.setStrokeColor(color)
        pdf.line(x1, HEIGHT - y1, x2, HEIGHT - y2)

    def rect(x, y, w, h, fill, stroke=None):
        pdf.setFillColor(fill)
        pdf.setStrokeColor(stroke or fill)
        pdf.setLineWidth(0.7)
        pdf.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=int(stroke is not None))

    def polygon(points, fill, stroke=NAVY, width=0.83):
        p = pdf.beginPath()
        p.moveTo(points[0][0], HEIGHT - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, HEIGHT - y)
        p.close()
        pdf.setStrokeColor(stroke)
        pdf.setFillColor(fill)
        pdf.setLineWidth(width)
        pdf.drawPath(p, stroke=1, fill=1)

    def arrow(x1, x2, y, color=RED):
        line(x1, y, x2 - 1, y, color, 1)
        polygon([(x2, y), (x2 - 4.1, y - 2.2), (x2 - 4.1, y + 2.2)], color, color, 0.4)

    def stage(left, right, head, body):
        roof, band, floor, bend = 3, 23, 186, 14
        p = pdf.beginPath()
        p.moveTo(left, HEIGHT - roof)
        p.lineTo(right, HEIGHT - roof)
        p.curveTo(right - bend, HEIGHT - 24, right - bend, HEIGHT - 165, right, HEIGHT - floor)
        p.lineTo(left, HEIGHT - floor)
        p.curveTo(left - bend, HEIGHT - 165, left - bend, HEIGHT - 24, left, HEIGHT - roof)
        p.close()
        pdf.setFillColor(body)
        pdf.drawPath(p, fill=1, stroke=0)
        pdf.saveState()
        pdf.clipPath(p, fill=0, stroke=0)
        rect(left - bend, roof, right - left + bend + 1, band - roof, head)
        pdf.restoreState()
        line(left, floor, right, floor, head, 1)
        edge = pdf.beginPath()
        edge.moveTo(left, HEIGHT - roof)
        edge.curveTo(left - bend, HEIGHT - 24, left - bend, HEIGHT - 165, left, HEIGHT - floor)
        pdf.setStrokeColor(head)
        pdf.setLineWidth(1.5)
        pdf.drawPath(edge)

    def report_form(x, y):
        for dx, dy in ((0, 0), (2.2, 2.2), (4.4, 4.4)):
            left, top = x + dx, y + dy
            rect(left, top, 11, 14, white, NAVY)
            line(left + 2.3, top + 4, left + 8.3, top + 4, NAVY)
            line(left + 2.3, top + 7, left + 7, top + 7, NAVY)

    def weather_icon(x, y):
        pdf.saveState()
        pdf.translate(x, HEIGHT - y)
        pdf.setFillColor(white)
        pdf.setStrokeColor(RED)
        pdf.setLineWidth(1)
        pdf.circle(16, -5, 4.3, fill=1, stroke=1)
        for a, b, c, d in ((16, 1, 16, 3), (20.6, -0.4, 22, 1),
                            (22.4, -5, 24.3, -5), (11.6, -0.6, 10.2, 0.8)):
            pdf.line(a, b, c, d)
        cloud = pdf.beginPath()
        cloud.moveTo(4, -15)
        cloud.curveTo(-1, -15, -1.4, -8.5, 4.3, -8)
        cloud.curveTo(5.6, -2.7, 13.8, -2.6, 15, -8.6)
        cloud.curveTo(21, -7.4, 23.2, -15, 17.5, -15)
        cloud.close()
        pdf.setStrokeColor(NAVY)
        pdf.setFillColor(white)
        pdf.drawPath(cloud, fill=1, stroke=1)
        for rx in (6, 11, 16):
            pdf.line(rx, -17.2, rx - 1.5, -20)
        pdf.restoreState()

    def zip_map(x, y):
        polygon([(x,y+3),(x+8,y),(x+8,y+13),(x,y+16)], white)
        polygon([(x+8,y),(x+16,y+3),(x+16,y+16),(x+8,y+13)], PALE)
        polygon([(x+16,y+3),(x+24,y),(x+24,y+13),(x+16,y+16)], white)
        line(x+2, y+10, x+6.2, y+8.5)
        line(x+18, y+9.6, x+22, y+8.2)
        pdf.saveState()
        pdf.translate(x + 12, HEIGHT - y)
        pin = pdf.beginPath()
        pin.moveTo(0, -8.3)
        pin.curveTo(-0.8, -5.1, -4.5, -1.7, -4.5, 1.4)
        pin.curveTo(-4.5, 7.5, 4.5, 7.5, 4.5, 1.4)
        pin.curveTo(4.5, -1.7, .8, -5.1, 0, -8.3)
        pin.close()
        pdf.setFillColor(RED)
        pdf.drawPath(pin, fill=1, stroke=0)
        pdf.setFillColor(white)
        pdf.circle(0, 1.6, 1.7, fill=1, stroke=0)
        pdf.restoreState()

    def urban_area(x, y):
        outline = [(0,10),(4,3),(10,3),(14,0),(20,2),(26,1),(30,5),(35,7),
                   (32,14),(35,18),(27,21),(22,20),(17,22),(10,20),(4,20),(2,15)]
        polygon([(x+a, y+b) for a,b in outline], white, MUTED)
        rect(x+6,y+10,4,7,PALE,NAVY)
        rect(x+11,y+5,5.8,12,NAVY)
        rect(x+17.8,y+9,4.6,8,PALE,NAVY)
        polygon([(x+23.2,y+13.5),(x+26.8,y+10),(x+30.4,y+13.5)],NAVY)
        rect(x+24.5,y+13.6,4.5,3.4,white,NAVY)
        line(x+5,y+17.5,x+30.2,y+17.5,NAVY,0.75)
        for dy in (7.2,10.5,13.8):
            for dx in (12.7,15):
                line(x+dx,y+dy,x+dx,y+dy+0.8,white,0.65)

    for left, right, head, body in [
        (16,137,NAVY,HexColor("#f7f9fb")),
        (137,242,HexColor("#24466c"),HexColor("#eff4f8")),
        (242,352,HexColor("#31557a"),HexColor("#f6f8fb")),
        (352,457,HexColor("#406387"),HexColor("#eff4f8")),
    ]:
        stage(left, right, head, body)
    rim = pdf.beginPath()
    rim.moveTo(457, HEIGHT - 3)
    rim.curveTo(469, HEIGHT - 24, 469, HEIGHT - 165, 457, HEIGHT - 186)
    pdf.setStrokeColor(RULE)
    pdf.setLineWidth(0.8)
    pdf.setDash([2.2,2])
    pdf.drawPath(rim)
    pdf.setDash([])

    label(21,16.5,"Daily inputs",10.2,bold=True,color=white)
    label(141,16.5,"Area and week",10.2,bold=True,color=white)
    label(246,16.5,"Forecast models",10.0,bold=True,color=white)
    label(356,16.5,"Evaluation",10.2,bold=True,color=white)

    label(15,39,"United States, 2020–2024",8,color=MUTED)
    report_form(13,51)
    label(32,59,"Outbreaks Near Me",8.1,bold=True)
    label(32,71,"Symptom reports",8)
    label(16,86,"3,135,554 reports",8.3,bold=True)
    label(16,97,"after cleaning",7.8,color=MUTED)
    line(15,105,117,105)
    weather_icon(12,115)
    label(41,121,"PRISM weather",8.4,bold=True)
    label(41,136,"Precipitation",8)
    label(41,148,"Temperature",8)
    line(119,75,123,75,RED,0.8)
    line(123,75,123,133,RED,0.8)
    line(119,133,123,133,RED,0.8)
    arrow(123,134,104)

    label(137,39,"ZIP and date match",8.2,bold=True)
    zip_map(140,57)
    arrow(168,185,65,NAVY)
    urban_area(191,52)
    label(152,86,"ZIP code",7.8,center=True)
    label(208,86,"CBSA",7.8,center=True)
    line(137,98,226,98)
    label(137,113,"Weekly predictors",8.4,bold=True)
    label(137,128,"Symptom rates",8)
    label(137,140,"Report composition",8)
    label(137,152,"Weather on report days",7.7)
    label(140,176,"730 retained areas",8.3,bold=True)
    arrow(226,239,46)

    label(244,39,"Origin week t",8.4,bold=True)
    label(242,59,"Persistence",8.5,bold=True)
    label(242,71,"Current event status",7.9,color=MUTED)
    label(242,87,"Lag-only logistic",8.5,bold=True)
    label(242,99,"Current smoothed rate",7.9,color=MUTED)
    line(242,108,336,108)
    label(242,124,"Base models",8.5,bold=True)
    label(242,136,"e.g. XGBoost, TCN",7.9,color=MUTED)
    label(242,147,"11 predictors",7.9,color=MUTED)
    label(245,164,"Ensembles",8.5,bold=True)
    label(246,176,"Base-model predictions",7.9,color=MUTED)
    arrow(337,350,46)

    label(354,39,"Target week t + 1",8.4,bold=True)
    label(352,58,"ONM event",8.5,bold=True)
    label(350,71,"Smoothed rate ≥ threshold",7.0)
    line(351,79,448,79)
    label(350,92,"2023 threshold 0.25",8.1,bold=True,color=RED)
    label(350,105,"0 symptom-positive",7.9)
    for cx,total in ((371,1),(421,5)):
        rate=.5/(total+1)
        color=RED if rate>=THRESHOLD_2023 else NAVY
        label(cx,120,f"{total} report" if total==1 else f"{total} reports",7.9,center=True)
        for i in range(total):
            pdf.setFillColor(white)
            pdf.setStrokeColor(NAVY)
            pdf.setLineWidth(.8)
            pdf.circle(cx+(i-(total-1)/2)*5.6, HEIGHT-128,1.9,fill=1,stroke=1)
        label(cx,143,f"{rate:.3f}",8.9,bold=True,color=color,center=True)
        label(cx,153,"Event" if rate>=THRESHOLD_2023 else "No event",7.7,bold=True,color=color,center=True)
    line(353,159,451,159)
    label(355,171,"55,141 forecasts",8.3,bold=True)
    label(356,181,"526 areas, 2022–2024",7.7,color=MUTED)

    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output vector PDF")
    draw_workflow(parser.parse_args().output)
