
import streamlit as st
import pandas as pd
from model import load_model
from config import LIVE_UPDATE_INTERVAL
from data_fetcher import get_live_matches
import time
import plotly.express as px
from datetime import datetime
import os
import pickle
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Проверка дали моделът съществува, ако не – създаваме примерен модел
if not os.path.exists("xgboost_model.pkl"):
    st.warning("Моделът не е намерен, създаваме примерен модел...")
    X, y = make_classification(n_samples=200, n_features=10, n_classes=3, n_informative=8, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_obj = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    model_obj.fit(X_train, y_train)
    with open("xgboost_model.pkl","wb") as f:
        pickle.dump(model_obj,f)
    st.success("Примерен модел е създаден!")

# Зареждане на модела
model = load_model()

st.set_page_config(page_title="Live Футбол Прогнози", layout="wide")
st.title("⚽ Live Футбол Прогнози – Streamlit Cloud")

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
