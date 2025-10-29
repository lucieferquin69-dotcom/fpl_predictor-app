import streamlit as st, pandas as pd, os, subprocess, plotly.express as px
from datetime import datetime

st.set_page_config(page_title="FPL Predictor", layout="wide", initial_sidebar_state="collapsed")
st.title("⚽ FPL Weekly Predictor Dashboard")

DATA_DIR="fpl_data"
pred_file=f"{DATA_DIR}/predicted_expected_points.csv"
lineup_file=f"{DATA_DIR}/recommended_lineup.csv"
chip_file=f"{DATA_DIR}/chip_recommendations.csv"

# --------------------------------------------------------------------
# Manual Update
# --------------------------------------------------------------------
if st.button("🔄 Update Data Now"):
    with st.spinner("Fetching & predicting..."):
        try:
            subprocess.run(["python","fpl_weekly_predictor.py"],check=True)
            st.success("✅ Updated successfully!")
        except Exception as e:
            st.error(e)

# --------------------------------------------------------------------
# Load Data
# --------------------------------------------------------------------
if not os.path.exists(pred_file):
    st.info("Click Update to load data.")
    st.stop()
pred=pd.read_csv(pred_file)
pred["position"]=pred["element_type"].map({1:"GK",2:"DEF",3:"MID",4:"FWD"})

# --------------------------------------------------------------------
# Filters & Player Search
# --------------------------------------------------------------------
st.sidebar.header("Filters")
sel_pos=st.sidebar.multiselect("Positions",["GK","DEF","MID","FWD"],default=["GK","DEF","MID","FWD"])
search=st.sidebar.text_input("Search Player")
filtered=pred[pred["position"].isin(sel_pos)]
if search:
    filtered=filtered[filtered["player_name"].str.contains(search,case=False)]

st.subheader("🌟 Predicted Points (Next GW)")
st.dataframe(filtered[["player_name","team","position","expected_points"]].sort_values("expected_points",ascending=False).head(25))

# Individual Player Stats
if search and not filtered.empty:
    player=filtered.iloc[0]
    st.markdown(f"### 📊 {player['player_name']} - Stats")
    st.write(player)

# --------------------------------------------------------------------
# Recommended XI
# --------------------------------------------------------------------
if os.path.exists(lineup_file):
    st.subheader("🏆 Recommended XI")
    xi=pd.read_csv(lineup_file)
    xi["position"]=xi["element_type"].map({1:"GK",2:"DEF",3:"MID",4:"FWD"})
    st.dataframe(xi[["player_name","position","expected_points","is_captain"]])

# --------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------
col1,col2=st.columns(2)
with col1:
    avg=pred.groupby("position")["expected_points"].mean().reset_index()
    st.plotly_chart(px.bar(avg,x="position",y="expected_points",title="Avg Expected Points by Position"),use_container_width=True)
with col2:
    top10=pred.sort_values("expected_points",ascending=False).head(10)
    st.plotly_chart(px.bar(top10,x="player_name",y="expected_points",color="position",title="Top 10 Players"),use_container_width=True)

# --------------------------------------------------------------------
# Chip Strategy
# --------------------------------------------------------------------
st.header("🎮 Chip Strategy Recommendations")
if os.path.exists(chip_file):
    chip=pd.read_csv(chip_file)
    st.dataframe(chip)
    fig=px.line(chip.melt(id_vars=["GW"],value_vars=["TripleCaptainGain","BenchBoostGain","FreeHitGain","WildcardGain"]),
                x="GW",y="value",color="variable",markers=True,
                title="Projected Gains by Chip")
    st.plotly_chart(fig,use_container_width=True)
    st.success(f"🧠 Best Triple Captain: {chip.loc[chip['TripleCaptainGain'].idxmax(),'TopCaptain']}")
    st.info(f"💺 Best Bench Boost GW: {int(chip.loc[chip['BenchBoostGain'].idxmax(),'GW'])}")
    st.warning(f"🎯 Best Free Hit GW: {int(chip.loc[chip['FreeHitGain'].idxmax(),'GW'])}")
    st.error(f"🔄 Best Wildcard GW: {int(chip.loc[chip['WildcardGain'].idxmax(),'GW'])}")

st.markdown(f"---  \n**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
