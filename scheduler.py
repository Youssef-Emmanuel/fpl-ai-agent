"""Windows Task Scheduler runs this every 15 minutes. From midnight on the day before the next FPL
deadline until 40 minutes before it, it runs the full pipeline once per gameweek and emails the report.
The long window means the report still goes out if the laptop is only on for part of that time.

    python scheduler.py               normal check (what the scheduled task runs)
    python scheduler.py --force       run the full pipeline now, whatever the time
    python scheduler.py --status      show the next deadline and when the run will happen
"""
import os
import sys
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)        # Task Scheduler may start us in another folder
sys.path.insert(0, str(Path.cwd()))

GIVE_UP_BEFORE = timedelta(minutes=40)           # too close to the deadline: don't start
MAX_ATTEMPTS = 8
RETRY_GAP = 60 * 60                              # seconds to wait after a failed attempt
LOCK_MAX_AGE = 90 * 60                           # seconds; an older lock is from a crashed run
RUNS = Path("data/runs")


def now():
    return datetime.now(timezone.utc)


def next_deadline():
    from fpl_ai.fetch import get, next_gameweek
    gw, deadline = next_gameweek(get("bootstrap-static/"))
    if gw is None:
        return None, None
    return gw, datetime.fromisoformat(deadline.replace("Z", "+00:00"))


def local(dt):
    return dt.astimezone().strftime("%a %d %b %H:%M")


def window_start(deadline):
    """Midnight (local time) at the start of the day before the deadline."""
    day_before = deadline.astimezone() - timedelta(days=1)
    return day_before.replace(hour=0, minute=0, second=0, microsecond=0)


def waiting_after_failure(gw):
    """True if the last attempt failed less than RETRY_GAP ago."""
    f = RUNS / f"gw{gw}.attempts"
    return f.exists() and time.time() - f.stat().st_mtime < RETRY_GAP


def run_pipeline(gw, deadline):
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = RUNS / "running.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < LOCK_MAX_AGE:
        return "another run is in progress"
    lock.touch()
    attempts_file = RUNS / f"gw{gw}.attempts"
    attempts = int(attempts_file.read_text()) + 1 if attempts_file.exists() else 1
    attempts_file.write_text(str(attempts))

    log_path = Path("data/logs") / f"gw{gw}_{now():%Y%m%d_%H%M}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            print(f"GW{gw} run, attempt {attempts}, deadline {local(deadline)}")
            import run_gameweek
            run_gameweek.run(quick=False, send=True)
        (RUNS / f"gw{gw}.done").touch()
        return f"done, log in {log_path}"
    except Exception:
        err = traceback.format_exc()
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n" + err)
        final = attempts >= MAX_ATTEMPTS or deadline - now() <= GIVE_UP_BEFORE + timedelta(minutes=15)
        if final:                                 # only email when giving up, not on every failed try
            (RUNS / f"gw{gw}.done").touch()
            try:
                from fpl_ai import notify
                notify.send_error(f"GW{gw}: giving up after {attempts} attempt(s)\n{err}")
            except Exception:
                pass
        return f"failed, see {log_path}"
    finally:
        lock.unlink(missing_ok=True)


def main():
    gw, deadline = next_deadline()
    if gw is None:
        print("Season finished.")
        return
    left = deadline - now()
    start = window_start(deadline)
    if "--status" in sys.argv:
        if (RUNS / f"gw{gw}.done").exists():
            state = "already done"
        else:
            state = f"will run any time from {local(start)} until {local(deadline - GIVE_UP_BEFORE)}"
        h, m = divmod(int(left.total_seconds()) // 60, 60)
        print(f"Next: GW{gw}, deadline {local(deadline)} ({h}h {m}m from now); {state}")
        return
    if "--force" in sys.argv:
        (RUNS / f"gw{gw}.done").unlink(missing_ok=True)
        print(run_pipeline(gw, deadline))
        return
    if (RUNS / f"gw{gw}.done").exists() or not (start <= now() and left > GIVE_UP_BEFORE) \
            or waiting_after_failure(gw):
        return                                    # nothing to do this time
    print(run_pipeline(gw, deadline))


if __name__ == "__main__":
    main()
