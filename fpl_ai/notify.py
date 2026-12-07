"""Email the weekly report (and failure alerts) through Gmail.

.env needs:
    GMAIL_ADDRESS=you@gmail.com
    GMAIL_APP_PASSWORD=abcdefghijklmnop      # 16-letter app password, NOT your normal password
    REPORT_TO=you@gmail.com                  # optional, defaults to GMAIL_ADDRESS
"""
import json
import os
import re
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from dotenv import load_dotenv

STYLE = {  # inline styles: email apps ignore most <style> blocks
    "h1": "font-size:22px;margin:0 0 8px;color:#1a1a2e",
    "h2": "font-size:17px;margin:22px 0 6px;padding-bottom:4px;border-bottom:2px solid #37003c;color:#37003c",
    "h3": "font-size:15px;margin:16px 0 4px;color:#1a1a2e",
    "p": "margin:6px 0;line-height:1.5",
    "ul": "margin:6px 0;padding-left:20px",
    "ol": "margin:6px 0;padding-left:20px",
    "li": "margin:3px 0;line-height:1.45",
    "table": "border-collapse:collapse;margin:8px 0;font-size:14px;width:100%",
    "th": "background:#37003c;color:#fff;padding:6px 8px;text-align:left",
    "td": "border-bottom:1px solid #e3e3e3;padding:5px 8px",
    "code": "background:#f3f3f3;padding:1px 4px;border-radius:3px",
}


RETRIES = 3


def settings():
    load_dotenv()
    user = os.getenv("GMAIL_ADDRESS")
    pwd = (os.getenv("GMAIL_APP_PASSWORD") or "").replace(" ", "")
    if not user or not pwd:
        raise RuntimeError("GMAIL_ADDRESS and GMAIL_APP_PASSWORD must be set in .env")
    return user, pwd, os.getenv("REPORT_TO") or user


def to_html(md_text):
    try:
        import markdown
        body = markdown.markdown(md_text, extensions=["tables", "sane_lists"])
    except ImportError:  # still readable without the library
        from html import escape
        body = f"<pre style='white-space:pre-wrap;font-family:inherit'>{escape(md_text)}</pre>"
    for tag, css in STYLE.items():
        body = re.sub(rf"<{tag}(?=[ >])", f'<{tag} style="{css}"', body)
    return ("<div style=\"font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;font-size:15px;"
            "color:#222;max-width:680px;margin:0 auto;padding:8px\">" + body +
            "<p style=\"color:#888;font-size:12px;margin-top:24px\">Sent by your FPL AI pipeline. "
            "Moves are recommendations: apply them in the FPL app.</p></div>")


def plain(text):
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text)   # drop Markdown bold for subject lines


def send(subject, md_text, attachment=None):
    user, pwd, to = settings()
    msg = EmailMessage()
    msg["Subject"] = plain(subject)
    msg["From"] = f"FPL AI <{user}>"
    msg["To"] = to
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="fpl-ai.local")
    msg.set_content(md_text)                         # plain-text version
    msg.add_alternative(to_html(md_text), subtype="html")
    if attachment:
        maintype, subtype = ("application", "pdf") if attachment.endswith(".pdf") else ("text", "markdown")
        with open(attachment, "rb") as f:
            msg.add_attachment(f.read(), maintype=maintype, subtype=subtype,
                               filename=os.path.basename(attachment))
    for attempt in range(1, RETRIES + 1):          # uploads sometimes stall; try again before giving up
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=180) as s:
                s.login(user, pwd)
                s.send_message(msg)
            return
        except (smtplib.SMTPServerDisconnected, OSError) as e:
            if attempt == RETRIES:
                raise
            print(f"  email attempt {attempt} failed ({type(e).__name__}), retrying in {30 * attempt}s")
            time.sleep(30 * attempt)


def send_report(headline, text, file_path):
    """Short email; the full report goes in a branded PDF attachment."""
    from fpl_ai import pdf
    gw = int(re.search(r"gw(\d+)", os.path.basename(file_path)).group(1))
    decision = None
    if os.path.exists(f"data/decisions/gw{gw}.json"):
        with open(f"data/decisions/gw{gw}.json", encoding="utf-8") as f:
            decision = json.load(f)["decision"]
    pdf_path = pdf.render(text, os.path.splitext(file_path)[0] + ".pdf", gw, decision)
    deadline = pdf.deadline_text(gw)
    body = (f"{headline}\n\n"
            f"The full Gameweek {gw} report is attached as a PDF"
            + (f". Deadline: **{deadline}**." if deadline else "."))
    send(headline, body, pdf_path)


def send_error(text):
    send("⚠️ FPL pipeline problem", "## The pipeline hit an error\n\n```\n" + text[-6000:] + "\n```")


if __name__ == "__main__":
    send("✅ FPL AI is connected",
         "# It works\n\nWeekly reports will arrive here about **2 hours before each deadline**.\n\n"
         "| Check | Status |\n|---|---|\n| Gmail login | OK |\n| Formatting | OK |")
    print("Test email sent to", settings()[2])
