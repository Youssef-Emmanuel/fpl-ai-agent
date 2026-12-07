"""FPL-style graphics for the PDF report: pitch view with shirts, and transfer cards.

Shirts come from the FPL site (cached in data/shirts/); if one can't be downloaded a plain
purple shirt is drawn instead, so the report never fails because of an image.
"""
import io
import json
import os

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont

from fpl_ai.fetch import connect

PURPLE, GREEN, PINK, CYAN = "#37003C", "#00FF85", "#E90052", "#04F5FF"
INK, WHITE = "#1A0620", "#FFFFFF"
FONTS = "C:/Windows/Fonts/"
SHIRT_URL = "https://fantasy.premierleague.com/dist/img/shirts/standard/shirt_{code}{gk}-220.png"
SHIRT_DIR = "data/shirts"
W = 1800                                     # image width in px (~260 dpi across the PDF page)


def font(size, weight="bold"):
    files = {"bold": ("segoeuib", "arialbd"), "semi": ("seguisb", "arialbd"), "regular": ("segoeui", "arial")}
    for f in files[weight]:
        try:
            return ImageFont.truetype(FONTS + f + ".ttf", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


# ---------- data ----------

def team_codes():
    """FPL team id -> shirt code, from the latest saved bootstrap."""
    db = connect()
    row = db.execute("SELECT body FROM raw WHERE kind = 'bootstrap' ORDER BY fetched_at DESC LIMIT 1").fetchone()
    db.close()
    return {t["id"]: t["code"] for t in json.loads(row[0])["teams"]}


def player_info(ids, gw):
    """id -> name, team, position, price, xPts and fixture text for gameweek gw."""
    ids = [int(i) for i in ids]
    q = ",".join("?" * len(ids))
    db = connect()
    pl = pd.read_sql(f"SELECT id, web_name, team, team_name, position, price, status, "
                     f"chance_of_playing_next_round AS chance FROM players WHERE id IN ({q})", db, params=ids)
    x = pd.read_sql(f"SELECT element, xpts, opp_name, was_home FROM xpts WHERE event = ? AND element IN ({q})",
                    db, params=[gw] + ids)
    db.close()
    codes = team_codes()
    info = {}
    for r in pl.itertuples():
        rows = x[x["element"] == r.id]
        fixture = ", ".join(f"{o} ({'H' if h else 'A'})" for o, h in zip(rows["opp_name"], rows["was_home"]))
        chance = None if pd.isna(r.chance) else int(r.chance)
        info[r.id] = {"name": r.web_name, "team": r.team_name, "pos": r.position, "price": r.price,
                      "code": codes.get(r.team), "xpts": float(rows["xpts"].sum()),
                      "fixture": fixture or "No match", "chance": chance}
    return info


# ---------- shirts ----------

def shirt(code, goalkeeper=False):
    """Shirt image (RGBA), downloaded once and cached."""
    gk = "_1" if goalkeeper else ""
    path = f"{SHIRT_DIR}/shirt_{code}{gk}-220.png"
    try:
        if not os.path.exists(path):
            r = requests.get(SHIRT_URL.format(code=code, gk=gk), timeout=20, headers={"User-Agent": "fpl-ai/0.1"})
            r.raise_for_status()
            os.makedirs(SHIRT_DIR, exist_ok=True)
            with open(path, "wb") as f:
                f.write(r.content)
        return Image.open(path).convert("RGBA")
    except Exception:
        return plain_shirt(goalkeeper)


def plain_shirt(goalkeeper=False):
    img = Image.new("RGBA", (220, 220), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    body = [(60, 30), (90, 20), (130, 20), (160, 30), (205, 70), (180, 105), (162, 92),
            (162, 205), (58, 205), (58, 92), (40, 105), (15, 70)]
    d.polygon(body, fill=GREEN if goalkeeper else PURPLE)
    return img


def save(img, path, width=1300):
    """Downscale (still ~200 dpi in the PDF) and save as JPEG to keep the email attachment small."""
    img = img.convert("RGB")
    img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
    img.save(path, quality=85, optimize=True)


def paste_shirt(canvas, img, cx, top, width):
    width = int(width)
    img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
    canvas.alpha_composite(img, (int(cx - width / 2), int(top)))
    return img.height


# ---------- drawing helpers ----------

def text_center(d, cx, y, text, fnt, fill):
    w = d.textlength(text, font=fnt)
    d.text((cx - w / 2, y), text, font=fnt, fill=fill)


def fit(d, text, size, max_w, weight="bold"):
    """Largest font (down to 60%) that fits max_w; truncate if still too long."""
    for s in range(size, int(size * 0.6), -1):
        f = font(s, weight)
        if d.textlength(text, font=f) <= max_w:
            return text, f
    while len(text) > 3 and d.textlength(text + "…", font=f) > max_w:
        text = text[:-1]
    return text + "…", f


def badge(d, cx, cy, r, letter, fill, fg=WHITE, outline=None):
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=4 if outline else 0)
    f = font(int(r * 1.15))
    w = d.textlength(letter, font=f)
    box = f.getbbox(letter)
    d.text((cx - w / 2, cy - (box[1] + box[3]) / 2), letter, font=f, fill=fg)


def player_card(canvas, d, p, cx, top, captain=False, vice=False, new=False, scale=1.0):
    """Shirt + name plate + fixture plate, centred on cx."""
    sw, pw = int(150 * scale), int(250 * scale)
    h = paste_shirt(canvas, shirt(p["code"], p["pos"] == "GKP"), cx, top, sw)
    sx0, sx1 = cx - sw / 2, cx + sw / 2
    if captain or vice:
        badge(d, sx1 - 4, top + 26 * scale, 25 * scale, "C" if captain else "V", INK, outline=WHITE)
    if new:
        f = font(int(21 * scale))
        tw = d.textlength("IN", font=f)
        d.rounded_rectangle((sx0 - 10, top + 8, sx0 - 10 + tw + 24 * scale, top + 8 + 36 * scale),
                            radius=10, fill=GREEN)
        d.text((sx0 + 2 * scale, top + 10 * scale), "IN", font=f, fill=PURPLE)
    if p["chance"] is not None and p["chance"] < 100:
        colour = "#FFC800" if p["chance"] >= 50 else PINK
        badge(d, sx0 + 6, top + h - 30 * scale, 22 * scale, "!", colour, fg=INK if p["chance"] >= 50 else WHITE)

    y = top + h + 4
    name, f = fit(d, p["name"], int(30 * scale), pw - 16)
    d.rounded_rectangle((cx - pw / 2, y, cx + pw / 2, y + 46 * scale), radius=8, fill=WHITE)
    text_center(d, cx, y + 4 * scale, name, f, INK)
    y += 46 * scale
    sub = f"{p['fixture']}  ·  {p['xpts']:.1f}"
    sub, f2 = fit(d, sub, int(24 * scale), pw - 16, "semi")
    d.rounded_rectangle((cx - pw / 2, y - 6, cx + pw / 2, y + 40 * scale), radius=8, fill=PURPLE)
    d.rectangle((cx - pw / 2, y - 6, cx + pw / 2, y + 4), fill=PURPLE)
    text_center(d, cx, y + 3 * scale, sub, f2, WHITE)


# ---------- pitch ----------

def pitch(gw, xi, bench, captain, vice, new=(), out_path=None):
    """Draw the starting XI on a pitch with the bench underneath; returns the PNG path."""
    info = player_info(list(xi) + list(bench), gw)
    xi, bench = [int(p) for p in xi], [int(p) for p in bench]
    new = {int(p) for p in new}
    PH, BH = 1560, 470                           # pitch height, bench height
    img = Image.new("RGBA", (W, PH + BH), WHITE)
    d = ImageDraw.Draw(img)

    # stripes + markings
    bands = 10
    for i in range(bands):
        d.rectangle((0, i * PH / bands, W, (i + 1) * PH / bands), fill="#2F9E4F" if i % 2 else "#38AB59")
    line = (255, 255, 255, 150)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    o = ImageDraw.Draw(over)
    m = 40
    o.rectangle((m, m, W - m, PH + 200), outline=line, width=5)                    # touchlines
    o.rectangle((W * 0.2, m, W * 0.8, m + PH * 0.2), outline=line, width=5)        # penalty box
    o.rectangle((W * 0.36, m, W * 0.64, m + PH * 0.075), outline=line, width=5)    # six-yard box
    o.arc((W / 2 - 170, m + PH * 0.2 - 110, W / 2 + 170, m + PH * 0.2 + 110), 0, 180, fill=line, width=5)
    o.line((m, PH - 60, W - m, PH - 60), fill=line, width=5)                       # halfway line
    o.arc((W / 2 - 230, PH - 290, W / 2 + 230, PH + 170), 180, 360, fill=line, width=5)
    img.alpha_composite(over)
    d = ImageDraw.Draw(img)

    rows = {"GKP": 60, "DEF": 430, "MID": 800, "FWD": 1170}
    for pos, top in rows.items():
        players = [p for p in xi if info[p]["pos"] == pos]
        n = len(players)
        for k, p in enumerate(players):
            cx = W * (k + 1) / (n + 1)
            player_card(img, d, info[p], cx, top, captain=p == int(captain), vice=p == int(vice), new=p in new)

    # bench
    d.rectangle((0, PH, W, PH + BH), fill="#EFE8F1")
    d.rectangle((0, PH, W, PH + 8), fill=GREEN)
    d.text((48, PH + 26), "BENCH", font=font(30), fill=PURPLE)
    labels = ["GKP", "1", "2", "3"]
    for k, p in enumerate(bench):
        cx = W * (k + 1) / 5
        f = font(24, "semi")
        text_center(d, cx, PH + 70, labels[k] if k < len(labels) else str(k), f, "#7A6A80")
        player_card(img, d, info[p], cx, PH + 105, new=p in new, scale=0.92)

    out_path = out_path or f"data/reports/gw{gw}_pitch.jpg"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save(img, out_path)
    return out_path


# ---------- transfers ----------

def transfers(gw, outs, ins, out_path=None):
    """One card per transfer: OUT player -> IN player, matched by position. Returns PNG path or None."""
    if not ins:
        return None
    info = player_info(list(outs) + list(ins), gw)
    RH, gap = 250, 26
    img = Image.new("RGBA", (W, len(ins) * (RH + gap) - gap), WHITE)
    d = ImageDraw.Draw(img)
    card_w = 760
    for k, (o, n) in enumerate(zip(outs, ins)):
        y = k * (RH + gap)
        for side, pid, x0 in (("OUT", int(o), 0), ("IN", int(n), W - card_w)):
            p = info[pid]
            accent = PINK if side == "OUT" else GREEN
            d.rounded_rectangle((x0, y, x0 + card_w, y + RH), radius=22, fill="#F7F2F8")
            d.rounded_rectangle((x0, y, x0 + 26, y + RH), radius=12, fill=accent)
            d.rectangle((x0 + 14, y, x0 + 26, y + RH), fill=accent)
            paste_shirt(img, shirt(p["code"], p["pos"] == "GKP"), x0 + 150, y + 32, 186 * 0.7)
            tx = x0 + 270
            f_tag = font(24)
            tag_w = d.textlength(side, font=f_tag) + 28
            d.rounded_rectangle((tx, y + 30, tx + tag_w, y + 68), radius=10,
                                fill=accent)
            d.text((tx + 14, y + 33), side, font=f_tag, fill=WHITE if side == "OUT" else PURPLE)
            name, f = fit(d, p["name"], 48, card_w - 290)
            d.text((tx, y + 78), name, font=f, fill=INK)
            d.text((tx, y + 140), f"{p['team']} · {p['pos']} · £{p['price']:.1f}m", font=font(30, "regular"),
                   fill="#5B4B62")
            d.text((tx, y + 184), f"{p['xpts']:.1f} xPts  ·  {p['fixture']}", font=font(28, "semi"), fill=PURPLE)
        # arrow
        cy, ax0, ax1 = y + RH / 2, card_w + 40, W - card_w - 40
        d.ellipse(((ax0 + ax1) / 2 - 62, cy - 62, (ax0 + ax1) / 2 + 62, cy + 62), fill=PURPLE)
        mx = (ax0 + ax1) / 2
        d.polygon([(mx - 26, cy - 30), (mx + 30, cy), (mx - 26, cy + 30)], fill=GREEN)
        d.rectangle((mx - 44, cy - 9, mx - 20, cy + 9), fill=GREEN)
    out_path = out_path or f"data/reports/gw{gw}_transfers.jpg"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save(img, out_path)
    return out_path
