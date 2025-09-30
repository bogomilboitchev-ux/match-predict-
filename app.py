
import streamlit as st
import pandas as pd
from data_fetcher import get_live_matches
from model import load_model
from config import MODEL_PATH, LIVE_UPDATE_INTERVAL
import time
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="Live Футбол Прогнози", layout="wide")
st.title("⚽ Live Футбол Прогнози – Streamlit Cloud")

model = load_model()
history_df = pd.DataFrame()
placeholder = st.empty()

color_map = {'Домакин':'#28a745','Равен':'#ffc107','Гост':'#dc3545'}
HIGH_PROB_THRESHOLD = 0.7

st.sidebar.header("Филтри")
league_filter = st.sidebar.selectbox("Избери лига (ID)", [2790,140,135], index=0)
team_filter = st.sidebar.text_input("Филтър по отбор:", "")
minutes_filter = st.sidebar.slider("История (минути):", 1, 60, 15)

while True:
    live_matches = get_live_matches()
    if live_matches:
        live_matches = [m for m in live_matches if m['league']['league_id']==league_filter]
        if team_filter.strip():
            live_matches = [m for m in live_matches if team_filter.lower() in m['homeTeam']['team_name'].lower() or team_filter.lower() in m['awayTeam']['team_name'].lower()]
        data, match_names, events = [], [], []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for match in live_matches:
            home_team = match['homeTeam']['team_name']
            away_team = match['awayTeam']['team_name']
            match_name = f"{home_team} vs {away_team}"
            match_names.append(match_name)
            stats = match.get('statistics',{})
            if 'events' in match and match['events']:
                for ev in match['events']:
                    events.append({'Време':timestamp,'Мач':match_name,'Събитие':ev.get('type',''),'Отбор':ev.get('teamName',''),'Играч':ev.get('player','')})
            data.append({'home_team':home_team,'away_team':away_team,
                         'home_goals':match['score']['fulltime']['home'] or 0,
                         'away_goals':match['score']['fulltime']['away'] or 0,
                         'home_shots':stats.get('home_shots',0),'away_shots':stats.get('away_shots',0),
                         'home_possession':stats.get('home_possession',50),'away_possession':stats.get('away_possession',50),
                         'home_corners':stats.get('home_corners',0),'away_corners':stats.get('away_corners',0),
                         'home_yellow':stats.get('home_yellow',0),'away_yellow':stats.get('away_yellow',0)})

        df = pd.DataFrame(data)
        if not df.empty:
            df['home_team'] = pd.factorize(df['home_team'])[0]
            df['away_team'] = pd.factorize(df['away_team'])[0]

            probs = model.predict_proba(df)
            prob_df = pd.DataFrame(probs, columns=['Домакин','Равен','Гост'])
            prob_df['Мач'] = match_names
            prob_df['Най-вероятен'] = prob_df[['Домакин','Равен','Гост']].idxmax(axis=1)
            prob_df['Макс вероятност'] = prob_df[['Домакин','Равен','Гост']].max(axis=1)
            prob_df['Време'] = timestamp

            history_df = pd.concat([history_df, prob_df], ignore_index=True)
            history_df.to_csv("prediction_history.csv", index=False)

            high_prob_matches = prob_df[prob_df['Макс вероятност']>=HIGH_PROB_THRESHOLD]
            if not high_prob_matches.empty:
                st.sidebar.warning(f"⚠️ >70%: {', '.join(high_prob_matches['Мач'].tolist())}")

            cutoff = pd.to_datetime(datetime.now())-pd.to_timedelta(minutes_filter, unit='m')
            hist_cut = history_df[pd.to_datetime(history_df['Време'])>=cutoff]

            with placeholder.container():
                c1,c2 = st.columns(2)
                with c1:
                    st.subheader("Live Прогнози")
                    styled = prob_df.sort_values(by='Макс вероятност', ascending=False)
                    st.dataframe(styled[['Мач','Домакин','Равен','Гост','Най-вероятен','Макс вероятност']])
                with c2:
                    st.subheader("Събития")
                    if events:
                        st.dataframe(pd.DataFrame(events))
                    else:
                        st.write("Няма live събития")

                st.subheader("История на вероятностите")
                for match_name in hist_cut['Мач'].unique():
                    match_history = hist_cut[hist_cut['Мач']==match_name]
                    fig = px.line(match_history, x='Време', y=['Домакин','Равен','Гост'], title=f"{match_name}")
                    st.plotly_chart(fig, use_container_width=True)
    else:
        placeholder.text("Няма текущи live мачове.")
    time.sleep(LIVE_UPDATE_INTERVAL)
