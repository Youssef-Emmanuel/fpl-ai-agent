import sqlite3, pandas as pd

pd.set_option("display.width", None)
db = sqlite3.connect("data/fpl.db")
print(pd.read_sql("""
    SELECT web_name, team_name, position, price, form, total_points, expected_goal_involvements
    FROM players ORDER BY CAST(form AS REAL) DESC LIMIT 10
""", db))
print()
print(pd.read_sql("SELECT COUNT(*) AS rows, MAX(round) AS latest_gw FROM player_history", db))
