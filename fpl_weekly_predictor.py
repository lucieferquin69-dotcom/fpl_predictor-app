import pandas as pd, numpy as np, os, requests, joblib
from sklearn.ensemble import RandomForestRegressor

# --------------------------------------------------------------------
# Fetch Data
# --------------------------------------------------------------------
def fetch_fpl_data():
    base = "https://fantasy.premierleague.com/api/"
    players = requests.get(base + "bootstrap-static/").json()["elements"]
    df = pd.DataFrame(players)
    df["player_name"] = df["first_name"] + " " + df["second_name"]
    return df[["id","player_name","team","element_type",
               "now_cost","selected_by_percent",
               "total_points","minutes","goals_scored",
               "assists","clean_sheets","expected_goal_involvements"]]

# --------------------------------------------------------------------
# Train Simple Model & Predict
# --------------------------------------------------------------------
def train_and_predict(df):
    features = ["now_cost","minutes","goals_scored","assists","clean_sheets"]
    X = df[features]
    y = df["total_points"]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    df["expected_points"] = model.predict(X) / 38  # approx per GW
    return df, model

# --------------------------------------------------------------------
# Create Recommended XI
# --------------------------------------------------------------------
def select_team(df):
    gk  = df[df.element_type==1].nlargest(1,"expected_points")
    defs= df[df.element_type==2].nlargest(4,"expected_points")
    mids= df[df.element_type==3].nlargest(4,"expected_points")
    fwds= df[df.element_type==4].nlargest(2,"expected_points")
    team = pd.concat([gk,defs,mids,fwds])
    team["is_captain"] = team["expected_points"]==team["expected_points"].max()
    return team

# --------------------------------------------------------------------
# Chip Strategy Predictor
# --------------------------------------------------------------------
def predict_chips(df, lineup):
    gws = [1,2,3,4,5,6]
    rows=[]
    for gw in gws:
        bench=df.sample(4)
        bench_points=bench.expected_points.sum()
        top=df.nlargest(1,"expected_points").iloc[0]
        triple=top.expected_points*3
        best_xi=df.nlargest(11,"expected_points").expected_points.sum()
        cur_xi=lineup.expected_points.sum()
        free_hit=best_xi-cur_xi
        wc_gain=np.random.uniform(2,8) # placeholder logic
        rows.append(dict(GW=gw,TopCaptain=top.player_name,
                         TripleCaptainGain=round(triple,2),
                         BenchBoostGain=round(bench_points,2),
                         FreeHitGain=round(free_hit,2),
                         WildcardGain=round(wc_gain,2)))
    chip=pd.DataFrame(rows)
    return chip

# --------------------------------------------------------------------
# Main Routine
# --------------------------------------------------------------------
def run_pipeline():
    os.makedirs("fpl_data",exist_ok=True)
    df=fetch_fpl_data()
    preds,model=train_and_predict(df)
    team=select_team(preds)
    chips=predict_chips(preds,team)
    preds.to_csv("fpl_data/predicted_expected_points.csv",index=False)
    team.to_csv("fpl_data/recommended_lineup.csv",index=False)
    chips.to_csv("fpl_data/chip_recommendations.csv",index=False)
    joblib.dump(model,"fpl_data/model.pkl")

if __name__=="__main__":
    run_pipeline()
