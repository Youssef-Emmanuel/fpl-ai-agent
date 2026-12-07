"""Turn the Markdown weekly report into a branded PDF (FPL purple / green / pink / cyan)."""
import json
import os
import re
from datetime import datetime

import markdown
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xhtml2pdf import pisa
from xhtml2pdf.default import DEFAULT_FONT

from fpl_ai.fetch import connect

PURPLE, GREEN, PINK, CYAN = "#37003C", "#00FF85", "#E90052", "#04F5FF"
FONTS = "C:/Windows/Fonts/"
# CSS name -> (regular file, bold file); Arial is the fallback if Segoe UI is missing
FACES = {"body": ("segoeui", "segoeuib"), "semi": ("seguisb", "seguisb"), "sym": ("seguisym", "seguisym")}


def register_fonts():
    for css, (reg, bold) in FACES.items():
        if not os.path.exists(FONTS + reg + ".ttf"):
            reg, bold = "arial", "arialbd"
        name = "FPL-" + css
        pdfmetrics.registerFont(TTFont(name, FONTS + reg + ".ttf"))
        pdfmetrics.registerFont(TTFont(name + "-Bold", FONTS + bold + ".ttf"))
        for b, i in ((0, 0), (0, 1), (1, 0), (1, 1)):
            addMapping(name, b, i, name + ("-Bold" if b else ""))
        DEFAULT_FONT[css] = name

CSS = """
@page {
  size: a4 portrait;
  margin: 1.5cm 1.7cm 2.1cm 1.7cm;
  @frame footer { -pdf-frame-content: footer; bottom: 0.7cm; margin-left: 1.7cm; margin-right: 1.7cm; height: 1.1cm; }
}
body { font-family: Body; font-size: 9.6pt; color: #26232B; line-height: 1.45; }

.hero td { background-color: %(purple)s; color: #FFFFFF; padding: 14pt 16pt 4pt 16pt; }
.hero td.bottom { padding: 0 16pt 13pt 16pt; }
.kicker { font-family: Semi; font-size: 8pt; color: %(green)s; letter-spacing: 1.5pt; }
.title  { font-family: Body; font-weight: bold; font-size: 25pt; color: #FFFFFF; line-height: 1.1; }
.sub    { font-size: 8.8pt; color: #D9C7DE; }
.stripe td { height: 4pt; padding: 0; font-size: 1pt; }

.summary td { background-color: #E8FFF4; border-left: 4pt solid %(green)s;
              padding: 9pt 12pt; font-size: 10.5pt; color: %(purple)s; }

h1 { display: none; }
h2 { font-family: Body; font-weight: bold; font-size: 13.5pt; color: %(purple)s;
     margin: 16pt 0 5pt 0; padding-bottom: 3pt; border-bottom: 1.6pt solid %(green)s;
     -pdf-keep-with-next: true; }
h3 { font-family: Semi; font-size: 10.5pt; color: %(purple)s; margin: 10pt 0 3pt 0; -pdf-keep-with-next: true; }
p  { margin: 0 0 5pt 0; }
strong, b { color: #1A0620; }
ul, ol { margin: 0 0 5pt 0; padding-left: 14pt; }
li { margin: 0 0 3pt 0; }
code { font-family: Courier; font-size: 8.5pt; background-color: #F3EFF4; }

table.data { width: 100%%; margin: 4pt 0 8pt 0; }
table.data th { background-color: %(purple)s; color: #FFFFFF; font-family: Semi; font-size: 8.8pt;
                padding: 5pt 6pt 3pt 6pt; text-align: left; }
table.data td { padding: 4pt 6pt 2pt 6pt; border-bottom: 0.5pt solid #E4DAE7; font-size: 9.2pt; }
table.data tr.alt td { background-color: #F7F2F8; }
.cap { color: %(pink)s; font-weight: bold; }
.box { font-family: Sym; color: %(purple)s; font-size: 11pt; }
table.check { margin: 0 0 2pt 0; -pdf-keep-with-next: true; }
table.check td { padding: 2pt 0 0 0; vertical-align: top; }
table.check td.tick { width: 16pt; }

table.tiles { margin: 10pt 0 2pt 0; }
table.tiles td { background-color: #F7F2F8; border-top: 3pt solid %(green)s; padding: 7pt 6pt 5pt 8pt;
                 vertical-align: top; }
.tv { font-family: Body; font-weight: bold; font-size: 13pt; color: %(purple)s; line-height: 1.15; }
.tl { font-size: 7.4pt; color: #7A6A80; }
.pitch { text-align: center; margin: 2pt 0 0 0; }
.legend { font-size: 7.4pt; color: #7A6A80; text-align: center; margin-top: 3pt; }

#footer td { font-size: 7.6pt; color: #8A7F8E; border-top: 0.8pt solid %(purple)s; padding-top: 4pt; }
#footer .brand { color: %(purple)s; font-family: Semi; }
""" % {"purple": PURPLE, "green": GREEN, "pink": PINK, "cyan": CYAN}


def deadline_text(gw):
    """'Fri 23 Oct, 19:30' (local time) from the latest saved bootstrap, or '' if unavailable."""
    try:
        db = connect()
        row = db.execute("SELECT body FROM raw WHERE kind = 'bootstrap' ORDER BY fetched_at DESC LIMIT 1").fetchone()
        db.close()
        boot = json.loads(row[0])
        dl = next(e["deadline_time"] for e in boot["events"] if e["id"] == gw)
        return datetime.fromisoformat(dl.replace("Z", "+00:00")).astimezone().strftime("%a %d %b, %H:%M")
    except Exception:
        return ""


def body_html(md_text, pitch_html=""):
    """Markdown -> HTML, with the title and one-line summary pulled out for the header.
    If pitch_html is given it replaces the report's '## Team' section."""
    if pitch_html:
        md_text = re.sub(r"^## Team\b.*?(?=^## |\Z)", "PITCH-VIEW\n\n", md_text, flags=re.S | re.M)
    lines = md_text.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    summary = ""
    if lines and not lines[0].startswith(("#", "|", "- ", "* ", "1.")):
        summary, lines = lines[0], lines[1:]

    html = markdown.markdown("\n".join(loosen_lists(lines)), extensions=["tables", "sane_lists"])
    html = html.replace("<table>", '<table class="data" repeat="1">')
    html = stripe_rows(html)
    html = re.sub(r"<ul>((?:\s*<li>\s*\[[ xX]?\].*?</li>)+)\s*</ul>", checklist, html, flags=re.S)
    html = re.sub(r"\((C|VC)\)", r'<span class="cap">(\1)</span>', html)
    html = html.replace("<p>PITCH-VIEW</p>", pitch_html)
    summary_html = markdown.markdown(summary)[3:-4] if summary else ""   # strip the <p></p>
    return summary_html, html


LIST_ITEM = re.compile(r"^\s*([-*+]|\d+\.)\s")


def loosen_lists(lines):
    """Markdown needs a blank line before a list; Claude often puts one straight under a bold line."""
    out = []
    for line in lines:
        prev = out[-1] if out else ""
        if LIST_ITEM.match(line) and prev.strip() and not LIST_ITEM.match(prev) and not prev.startswith("    "):
            out.append("")
        out.append(line)
    return out


def checklist(m):
    """A '- [ ] item' list becomes tick-box lines without bullets."""
    items = re.findall(r"<li>\s*\[[ xX]?\]\s*(.*?)</li>", m.group(1), flags=re.S)
    return "".join(f'<table class="check"><tr><td class="tick"><span class="box">&#x2610;</span></td>'
                   f"<td>{t}</td></tr></table>" for t in items)


def stripe_rows(html):
    """Add class="alt" to every other body row (xhtml2pdf has no :nth-child)."""
    def tbody(m):
        rows = m.group(1).split("<tr>")
        out = rows[0]
        for i, r in enumerate(rows[1:]):
            out += ('<tr class="alt">' if i % 2 else "<tr>") + r
        return "<tbody>" + out + "</tbody>"
    return re.sub(r"<tbody>(.*?)</tbody>", tbody, html, flags=re.S)


def img_tag(path, width_pt):
    from PIL import Image
    with Image.open(path) as im:
        h = width_pt * im.height / im.width
    src = os.path.abspath(path).replace("\\", "/")
    return f'<img src="{src}" style="width:{width_pt:.0f}pt;height:{h:.0f}pt"/>'


def visuals(gw, decision, plans_file="data/plans.json"):
    """(tiles + transfer cards HTML, pitch HTML) for the decision; empty strings if anything is missing."""
    from fpl_ai import graphics
    try:
        with open(plans_file, encoding="utf-8") as f:
            data = json.load(f)
        same_gw = data.get("gw") == gw
        outs = [int(p) for p in decision["transfers_out"]]
        ins = [int(p) for p in decision["transfers_in"]]
        xi, bench = decision["starting_xi"], decision["bench_order"]
        info = graphics.player_info(list(xi) + list(bench) + outs, gw)
        chip = decision.get("chip")
        free_chip = chip in ("wildcard", "freehit")
        ft = data["free_transfers"] if same_gw else None
        hits = 0 if free_chip or ft is None else max(len(ins) - ft, 0)
        captain = info[int(decision["captain"])]
        total = sum(info[int(p)]["xpts"] for p in xi) + (2 if chip == "3xc" else 1) * captain["xpts"]
        if chip == "bboost":
            total += sum(info[int(p)]["xpts"] for p in bench)
        total -= 4 * hits
        bank = data["bank"] + sum(info[p]["price"] for p in outs) - sum(info[p]["price"] for p in ins) \
            if same_gw else None
        if ft is None:
            ft_text = "&ndash;"
        elif free_chip:
            ft_text = f"{ft} kept"
        else:
            ft_text = f"{min(ft - min(len(ins), ft) + 1, 5)} next GW"
        tiles = [
            (f"{total:.1f}", f"GW{gw} expected points"),
            (str(len(ins)) + (f" (&minus;{4 * hits})" if hits else ""), "Transfers"),
            (captain["name"], "Captain"),
            (chip.upper(), "Chip") if chip else (ft_text, "Free transfers"),
            (f"&pound;{bank:.1f}m" if bank is not None else "&ndash;", "Bank after"),
        ]
        cells = "".join(f'<td><div class="tv">{v}</div><div class="tl">{l}</div></td>' for v, l in tiles)
        top = f'<table class="tiles"><tr>{cells}</tr></table>'
        if ins:
            top += "<h2>Transfers</h2>" + img_tag(graphics.transfers(gw, outs, ins), 498)
        else:
            top += ('<h2>Transfers</h2><table class="summary"><tr><td><b>No transfers this week.</b> '
                    "The free transfer is saved for a bigger move later.</td></tr></table>")
        pitch = graphics.pitch(gw, xi, bench, decision["captain"], decision["vice_captain"], new=ins)
        pitch_html = ('<h2>Team</h2><div class="pitch">' + img_tag(pitch, 470) +
                      '</div><p class="legend">C captain &nbsp;·&nbsp; V vice-captain &nbsp;·&nbsp; '
                      "IN new signing &nbsp;·&nbsp; ! injury doubt &nbsp;·&nbsp; "
                      "under each player: opponent and expected points</p>")
        return top, pitch_html
    except Exception as e:
        print(f"(report graphics skipped: {e})")
        return "", ""


def render(md_text, out_path, gw, decision=None):
    register_fonts()
    top, pitch_html = visuals(gw, decision) if decision else ("", "")
    summary, body = body_html(md_text, pitch_html)
    deadline = deadline_text(gw)
    sub = " &nbsp;·&nbsp; ".join(x for x in [
        f"Deadline {deadline}" if deadline else "",
        f"Generated {datetime.now():%d %b %Y, %H:%M}"] if x)
    doc = f"""<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<div id="footer"><table><tr>
  <td><span class="brand">FPL AI</span> &nbsp;·&nbsp; Gameweek {gw} report &nbsp;·&nbsp;
      Recommendations only: apply moves in the FPL app</td>
  <td align="right" width="70">Page <pdf:pagenumber/> of <pdf:pagecount/></td>
</tr></table></div>

<table class="hero">
  <tr><td><span class="kicker">FPL AI &nbsp;·&nbsp; WEEKLY REPORT</span></td></tr>
  <tr><td style="padding-top:2pt"><span class="title">Gameweek {gw}</span></td></tr>
  <tr><td class="bottom"><span class="sub">{sub}</span></td></tr>
</table>
<table class="stripe"><tr>
  <td style="background-color:{GREEN}" width="55%">&nbsp;</td>
  <td style="background-color:{CYAN}" width="25%">&nbsp;</td>
  <td style="background-color:{PINK}" width="20%">&nbsp;</td>
</tr></table>
{f'<br/><table class="summary"><tr><td>{summary}</td></tr></table>' if summary else ''}
{top}
{body}
</body></html>"""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        result = pisa.CreatePDF(doc, dest=f, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF rendering failed with {result.err} error(s)")
    return out_path


if __name__ == "__main__":
    # python -m fpl_ai.pdf data/reports/gw8.md  ->  data/reports/gw8.pdf
    import sys
    src = sys.argv[1]
    gw = int(re.search(r"gw(\d+)", os.path.basename(src)).group(1))
    dec_path = f"data/decisions/gw{gw}.json"
    dec = None
    if os.path.exists(dec_path):
        with open(dec_path, encoding="utf-8") as f:
            dec = json.load(f)["decision"]
    with open(src, encoding="utf-8") as f:
        print(render(f.read(), os.path.splitext(src)[0] + ".pdf", gw, dec))
