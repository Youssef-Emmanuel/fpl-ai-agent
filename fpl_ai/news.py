import re
import difflib
import unicodedata
from datetime import datetime, timezone

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup

from fpl_ai.fetch import connect, get, next_gameweek
from fpl_ai.claude_client import ask_json

FEEDS = {
    "BBC": "https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml",
    "Sky": "https://www.skysports.com/rss/12040",
    "Guardian": "https://www.theguardian.com/football/premierleague/rss",
}
KEYWORDS = re.compile(
    r"injur|fitness|doubt|ruled out|sidelined|return|suspen|\bban\b|team news|press conference|"
    r"knock|hamstring|knee|ankle|groin|illness|scan|surgery|available|rotation|rested|dropped|benched",
    re.I)
HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-ai personal project)"}

PROMPT = """You extract Premier League player availability news for Fantasy Premier League.
Today is {today}. The next FPL gameweek is GW{gw} (deadline {deadline}).
Club codes: {teams}

Use ONLY the article text below. Do not search the web or use other knowledge.
For every Premier League player whose availability, fitness, suspension or likely selection
is mentioned, return a JSON list of objects:
{"player": full name as written, "club": club code from the list above,
 "status": "fit" | "doubtful" | "out" | "suspended" | "rotation_risk",
 "expected_return_gw": gameweek number or null,
 "confidence": number from 0 to 1,
 "evidence": one short sentence in your own words,
 "article": the article number in brackets}
If no player availability information is present, return [].

ARTICLES:
{articles}"""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS news_articles (
        url TEXT PRIMARY KEY, source TEXT, title TEXT, published TEXT,
        fetched_at TEXT, processed INT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS player_news (
        fetched_at TEXT, element INT, player TEXT, club TEXT, status TEXT,
        expected_return_gw INT, confidence REAL, evidence TEXT, url TEXT)""")


def collect():
    """Read the RSS feeds and store new articles. Irrelevant ones are marked processed."""
    db = connect()
    setup(db)
    seen = {r[0] for r in db.execute("SELECT url FROM news_articles")}
    relevant = 0
    for source, url in FEEDS.items():
        feed = feedparser.parse(url)
        for e in feed.entries:
            link = e.get("link")
            if not link or link in seen:
                continue
            title = e.get("title", "")
            summary = BeautifulSoup(e.get("summary", ""), "html.parser").get_text(" ", strip=True)
            is_relevant = bool(KEYWORDS.search(f"{title} {summary}"))
            relevant += is_relevant
            db.execute("INSERT OR IGNORE INTO news_articles VALUES (?,?,?,?,?,?)",
                       (link, source, title, e.get("published", ""), now(), 0 if is_relevant else 1))
            seen.add(link)
        print(f"  {source}: {len(feed.entries)} entries in feed")
    db.commit()
    db.close()
    print(f"New relevant articles: {relevant}")


def article_text(url, limit=1500):
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        return " ".join(p for p in paras if len(p) > 40)[:limit]
    except Exception:
        return ""


def norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def match_player(name, club, players):
    """Match a name from the news to an FPL player id."""
    pool = players[players["team_name"] == club]
    if pool.empty:
        pool = players
    names = {}
    for r in pool.itertuples():
        for k in (r.web_name, f"{r.first_name} {r.second_name}", r.second_name):
            names[norm(k)] = r.id
    target = norm(name)
    hit = difflib.get_close_matches(target, names.keys(), n=1, cutoff=0.8)
    if not hit and target:
        hit = difflib.get_close_matches(target.split()[-1], names.keys(), n=1, cutoff=0.85)
    return names[hit[0]] if hit else None


def extract(batch_size=8):
    """Send unprocessed articles to Claude in batches and store per-player news."""
    db = connect()
    setup(db)
    todo = pd.read_sql("SELECT * FROM news_articles WHERE processed = 0", db)
    if todo.empty:
        print("No new articles to process.")
        return

    gw, deadline = next_gameweek(get("bootstrap-static/"))
    teams = pd.read_sql("SELECT short_name, name FROM teams", db)
    team_list = ", ".join(f"{t.short_name}={t.name}" for t in teams.itertuples())
    players = pd.read_sql("SELECT id, web_name, first_name, second_name, team_name FROM players", db)

    for i in range(0, len(todo), batch_size):
        batch = todo.iloc[i:i + batch_size].reset_index(drop=True)
        articles = "\n\n".join(f"[{n}] {row.title}\n{article_text(row.url)}"
                               for n, row in batch.iterrows())
        prompt = (PROMPT.replace("{today}", now()[:10]).replace("{gw}", str(gw))
                  .replace("{deadline}", str(deadline)).replace("{teams}", team_list)
                  .replace("{articles}", articles))
        try:
            items = ask_json(prompt, model="haiku")
        except Exception as e:
            print(f"  batch {i // batch_size + 1} failed, will retry next run: {e}")
            continue

        rows = []
        for it in items:
            n = it.get("article")
            url = batch.loc[n, "url"] if isinstance(n, int) and 0 <= n < len(batch) else None
            pid = match_player(it.get("player", ""), it.get("club", ""), players)
            rows.append((now(), pid, it.get("player"), it.get("club"), it.get("status"),
                         it.get("expected_return_gw"), it.get("confidence"), it.get("evidence"), url))
        db.executemany("INSERT INTO player_news VALUES (?,?,?,?,?,?,?,?,?)", rows)
        db.executemany("UPDATE news_articles SET processed = 1 WHERE url = ?",
                       [(u,) for u in batch["url"]])
        db.commit()
        print(f"  batch {i // batch_size + 1}: {len(batch)} articles -> {len(rows)} player updates")
    db.close()


def report(days=3):
    db = connect()
    df = pd.read_sql("""
        SELECT n.player, n.club, n.status, n.expected_return_gw AS back_gw, n.confidence,
               p.status AS fpl_flag, p.chance_of_playing_next_round AS fpl_chance,
               n.element IS NULL AS unmatched, n.evidence
        FROM player_news n LEFT JOIN players p ON p.id = n.element
        WHERE n.fetched_at >= datetime('now', ?)
        ORDER BY n.fetched_at DESC""", db, params=(f"-{days} days",))
    db.close()
    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.width", 200)
    print(f"\n=== Player news, last {days} days ({len(df)} updates) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    collect()
    extract()
    report()
