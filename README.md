# FPL AI Agent

An automated Fantasy Premier League manager. Before every gameweek deadline it predicts points for
every player, finds the best legal transfer plans, lets Claude review them like a human manager would,
and emails you a branded PDF report with the final decision.

It only recommends moves: you still apply them yourself in the FPL app.

## How it works

Each run goes through eight steps (`run_gameweek.py`):

1. **FPL data**: players, prices, fixtures and per-gameweek history from the official FPL API, stored in SQLite (`data/fpl.db`).
2. **Top 100 managers**: what the current top 100 own, captain, buy, sell and which chips they play.
3. **Underlying stats**: recent per-90 form (xGI, xGC, points, minutes).
4. **News**: BBC, Sky Sports and Guardian RSS feeds, with Claude extracting injury and availability news per player.
5. **Expected points model**: a LightGBM ensemble trained on past seasons predicts xPts for the next 5 gameweeks: P(plays) × points if plays. It uses rolling form, last season's numbers, team strength and fixture matchups.
6. **Top-100 adjustment and optimiser**: xPts are nudged by what the top 100 are doing, with weights the pipeline learns from its own logged predictions. Then an integer-programming solver (PuLP + HiGHS) finds the 3 best legal 5-week plans: transfers, hits, starting XI, bench and captain.
7. **Claude's decision**: Claude investigates the plans with the read-only commands in `fpl_ai/tools.py`, looking for late injury news, captaincy consensus and marginal hits, and returns a decision. Python checks that it is legal and falls back to the solver's best plan if not.
8. **Report**: Claude writes the weekly report, which becomes a PDF with a pitch view and transfer cards and is emailed via Gmail.

## Requirements

- Windows (the PDF fonts and the scheduler use Windows)
- Python 3.12
- [Claude Code](https://claude.com/claude-code), installed and logged in. The pipeline calls Claude through your Claude Code login, so no Anthropic API key is needed.
- A Gmail account with an [app password](https://myaccount.google.com/apppasswords) for sending reports

## Setup

```powershell
git clone https://github.com/Youssef-Emmanuel/fpl-ai-agent.git
cd fpl-ai-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create your settings file from the template and fill it in:

```powershell
copy .env.example .env
```

| Setting | What it is |
|---|---|
| `FPL_TEAM_ID` | Your FPL team ID: the number in `fantasy.premierleague.com/entry/<id>/event/...` |
| `GMAIL_ADDRESS` | The Gmail account that sends the report |
| `GMAIL_APP_PASSWORD` | A 16-letter Gmail app password (not your normal password) |
| `REPORT_TO` | Where to send the report (optional, defaults to `GMAIL_ADDRESS`) |
| `FREE_TRANSFERS` | Optional: override the estimated number of free transfers |

`.env` is ignored by git. Never commit it.

Check that everything is connected, and download the past seasons the model trains on:

```powershell
python test_setup.py                                   # FPL team + Claude Code
python -m fpl_ai.notify                                # sends a test email
python -c "from fpl_ai import stats; stats.download_past_seasons()"
```

## Usage

Run the whole pipeline now:

```powershell
python run_gameweek.py              # full run, emails the report
python run_gameweek.py --quick      # skip the slow (~7 min) player-history download
python run_gameweek.py --no-report  # decide, but don't write or email the report
```

### Run automatically before every deadline

```powershell
powershell -ExecutionPolicy Bypass -File setup_schedule.ps1
```

This creates a Windows scheduled task that runs `scheduler.py` every 15 minutes. The scheduler runs
the pipeline once per gameweek, any time from midnight the day before the deadline until 40 minutes
before it, and retries if something fails.

```powershell
python scheduler.py --status   # next deadline and when the run will happen
python scheduler.py --force    # run now, whatever the time
```

### Explore the data yourself

These are the same tools Claude uses to make its decision:

```powershell
python -m fpl_ai.tools plans                      # the solver's top 3 plans
python -m fpl_ai.tools squad                      # your 15 with xPts, flags, top-100 ownership
python -m fpl_ai.tools player Salah               # fixtures, xPts breakdown, form, news
python -m fpl_ai.tools top MID --max-price 8      # best options by position
python -m fpl_ai.tools elite                      # what the top 100 are doing
python -m fpl_ai.tools news --days 3              # recent availability news
python -m fpl_ai.tools rerun --sell Haaland --max-hits 1   # re-solve with constraints
```

## Project layout

```
run_gameweek.py          the full pipeline
scheduler.py             deadline-aware runner for Windows Task Scheduler
setup_schedule.ps1       creates the scheduled task
fpl_ai/
  fetch.py               FPL API client and SQLite storage
  elite.py               top-100 managers' picks
  stats.py               past seasons and underlying form
  news.py                RSS news + Claude extraction
  model.py               LightGBM expected points model
  elite_signal.py        learned top-100 adjustment
  optimize.py            multi-week transfer solver
  agent.py               Claude's decision, with legality checks and fallback
  agent_instructions.md  the rules Claude follows when deciding
  tools.py               command-line tools for Claude (and you)
  report.py              Claude-written weekly report
  pdf.py, graphics.py    branded PDF, pitch view and transfer cards
  notify.py              Gmail delivery
  claude_client.py       calls Claude through Claude Code
```

Generated files (the database, logs, decisions and reports) stay local under `data/` and are not committed.

## Credits

- Data from the official [Fantasy Premier League API](https://fantasy.premierleague.com/)
- Past seasons from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)

Not affiliated with the Premier League or Fantasy Premier League.
