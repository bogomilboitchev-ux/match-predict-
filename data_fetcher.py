
import random

def get_live_matches():
    teams = ["Barcelona","Real Madrid","Chelsea","Liverpool","Bayern","Dortmund"]
    matches = []
    for i in range(3):
        home = random.choice(teams)
        away = random.choice([t for t in teams if t != home])
        match = {
            "homeTeam": {"team_name": home},
            "awayTeam": {"team_name": away},
            "score": {"fulltime":{"home": random.randint(0,3),"away": random.randint(0,3)}},
            "statistics": {
                "home_shots": random.randint(0,10),
                "away_shots": random.randint(0,10),
                "home_possession": random.randint(40,60),
                "away_possession": random.randint(40,60),
                "home_corners": random.randint(0,5),
                "away_corners": random.randint(0,5),
                "home_yellow": random.randint(0,3),
                "away_yellow": random.randint(0,3)
            },
            "league": {"league_id": 140},
            "events": [{"type":"goal","teamName":home,"player":"Player "+str(random.randint(1,11))}]
        }
        matches.append(match)
    return matches
