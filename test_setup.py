import os, requests
from dotenv import load_dotenv
from fpl_ai.claude_client import ask_claude

load_dotenv()
team = requests.get(f"https://fantasy.premierleague.com/api/entry/{os.getenv('FPL_TEAM_ID')}/").json()
print("FPL OK:", team["name"], "| rank:", team["summary_overall_rank"])
print("Claude OK:", ask_claude("Say 'Claude connected' and nothing else."))
