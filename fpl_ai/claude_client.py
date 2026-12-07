import os
import sys
import json
import shutil
import subprocess

# When the scheduled task runs in the background, don't pop up a console window for Claude Code
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def ask_claude(prompt, model="haiku", extra_args=None, timeout=900):
    """Send a prompt to Claude through Claude Code (your subscription) and return the text reply."""
    exe = shutil.which("claude")
    if exe is None:
        raise RuntimeError("Claude Code not found. Install it and reopen PowerShell.")

    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)  # make sure your subscription login is used

    cmd = [exe, "-p", "--output-format", "json", "--model", model] + (extra_args or [])
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                       env=env, timeout=timeout, creationflags=NO_WINDOW)

    if r.returncode != 0:
        raise RuntimeError(f"Claude Code failed:\n{r.stderr or r.stdout}")

    return json.loads(r.stdout)["result"]


def ask_json(prompt, model="haiku", extra_args=None, retries=1):
    """Like ask_claude, but asks for JSON and parses it. Retries if the reply isn't valid JSON."""
    prompt += "\n\nReply with ONLY valid JSON. No explanation, no code fences."
    for attempt in range(retries + 1):
        text = ask_claude(prompt, model, extra_args).strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            if attempt == retries:
                raise


if __name__ == "__main__":
    # quick self-test: python -m fpl_ai.claude_client
    print(ask_claude("Say 'Claude connected' and nothing else."))
    print(ask_json('Return {"ok": true}'))
