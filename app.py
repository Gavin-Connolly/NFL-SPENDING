"""
NFL Cap Allocation & Winning dashboard
======================================
Answers three questions for NFL executives and general managers, using ten
seasons (2016-2025) of contract data from OverTheCap plus regular-season results:

  Q1. Which positions are over- or undervalued?  (elite spending vs. winning,
      and where winning teams find low-salary "budget" contributors)
  Q2. Does spending equal winning?
  Q3. What do teams that win 60%+ of their games have in common?

Run locally:   streamlit run app.py
Deploy:        push app.py, requirements.txt and historical_contracts.parquet
               to GitHub, then point Streamlit Community Cloud at app.py.
"""

import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NFL Cap Allocation & Winning", page_icon="🏈", layout="wide")
alt.data_transformers.disable_max_rows()

# =============================================================================
# 1. CONSTANTS
# =============================================================================
DATA_FILES = ["historical_contracts.parquet", "historical_contracts__1_.parquet"]
LOAD_COLS = ["player", "position", "team", "year_signed", "years", "apy", "apy_cap_pct", "otc_id"]
FIRST_SEASON, LAST_SEASON = 2016, 2025
MIN_SAMPLE = 15  # smallest number of team-seasons we trust for a position verdict
ROSTER_LIMIT = 53  # only each team's 53 largest contracts per season are counted

# Columns of the heatmap / bars follow the way a roster is built.
POSITIONS = ["QB", "RB", "FB", "WR", "TE",
             "LT", "LG", "C", "RG", "RT",
             "IDL", "ED", "LB", "CB", "S",
             "K", "P", "LS"]
UNIT = {**{p: "Offense" for p in POSITIONS[:10]},
        **{p: "Defense" for p in POSITIONS[10:15]},
        **{p: "Special teams" for p in POSITIONS[15:]}}
UNIT_COLORS = alt.Scale(domain=["Offense", "Defense", "Special teams"],
                        range=["#1f77b4", "#d62728", "#7f7f7f"])

# Team order matches the original notebook (alphabetical by nickname).
TEAM_NAMES = ["Bears", "Bengals", "Bills", "Broncos", "Browns", "Buccaneers", "Cardinals",
              "Chargers", "Chiefs", "Colts", "Commanders", "Cowboys", "Dolphins", "Eagles",
              "Falcons", "Giants", "Jaguars", "Jets", "Lions", "Packers", "Panthers",
              "Patriots", "Raiders", "Rams", "Ravens", "Saints", "Seahawks", "Steelers",
              "Texans", "Titans", "Vikings", "49ers"]

ABBR_TO_NICKNAME = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers",
    "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos",
    "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars",
    "KC": "Chiefs", "LAC": "Chargers", "LAR": "Rams", "LV": "Raiders", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets",
    "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks", "SF": "49ers", "TB": "Buccaneers",
    "TEN": "Titans", "WAS": "Commanders",
}

# Contracts that changed hands are stored like "NYJ/GB". The contract is credited
# to one team only (no double counting). 0 = first team listed, -1 = last listed.
TRADED_CONTRACT_TEAM_INDEX = 0

# Regular-season records as "W-L-T", in TEAM_NAMES order.
# Source: nflverse game results (regular season only). 2016-2023 are identical to the
# original notebook; 2024 and 2025 were corrected (the notebook's totals for those two
# seasons did not add up to the number of games actually played).
STANDINGS = {
    2016: [
        "3-13-0", "6-9-1", "7-9-0", "9-7-0", "1-15-0", "9-7-0", "7-8-1", "5-11-0",
        "12-4-0", "8-8-0", "8-7-1", "13-3-0", "10-6-0", "7-9-0", "11-5-0", "11-5-0",
        "3-13-0", "5-11-0", "9-7-0", "10-6-0", "6-10-0", "14-2-0", "12-4-0", "4-12-0",
        "8-8-0", "7-9-0", "10-5-1", "11-5-0", "9-7-0", "9-7-0", "8-8-0", "2-14-0",
    ],
    2017: [
        "5-11-0", "7-9-0", "9-7-0", "5-11-0", "0-16-0", "5-11-0", "8-8-0", "9-7-0",
        "10-6-0", "4-12-0", "7-9-0", "9-7-0", "6-10-0", "13-3-0", "10-6-0", "3-13-0",
        "10-6-0", "5-11-0", "9-7-0", "7-9-0", "11-5-0", "13-3-0", "6-10-0", "11-5-0",
        "9-7-0", "11-5-0", "9-7-0", "13-3-0", "4-12-0", "9-7-0", "13-3-0", "6-10-0",
    ],
    2018: [
        "12-4-0", "6-10-0", "6-10-0", "6-10-0", "7-8-1", "5-11-0", "3-13-0", "12-4-0",
        "12-4-0", "10-6-0", "7-9-0", "10-6-0", "7-9-0", "9-7-0", "7-9-0", "5-11-0",
        "5-11-0", "4-12-0", "6-10-0", "6-9-1", "7-9-0", "11-5-0", "4-12-0", "13-3-0",
        "10-6-0", "13-3-0", "10-6-0", "9-6-1", "11-5-0", "9-7-0", "8-7-1", "4-12-0",
    ],
    2019: [
        "8-8-0", "2-14-0", "10-6-0", "7-9-0", "6-10-0", "7-9-0", "5-10-1", "5-11-0",
        "12-4-0", "7-9-0", "3-13-0", "8-8-0", "5-11-0", "9-7-0", "7-9-0", "4-12-0",
        "6-10-0", "7-9-0", "3-12-1", "13-3-0", "5-11-0", "12-4-0", "7-9-0", "9-7-0",
        "14-2-0", "13-3-0", "11-5-0", "8-8-0", "10-6-0", "9-7-0", "10-6-0", "13-3-0",
    ],
    2020: [
        "8-8-0", "4-11-1", "13-3-0", "5-11-0", "11-5-0", "11-5-0", "8-8-0", "7-9-0",
        "14-2-0", "11-5-0", "7-9-0", "6-10-0", "10-6-0", "4-11-1", "4-12-0", "6-10-0",
        "1-15-0", "2-14-0", "5-11-0", "13-3-0", "5-11-0", "7-9-0", "8-8-0", "10-6-0",
        "11-5-0", "12-4-0", "12-4-0", "12-4-0", "4-12-0", "11-5-0", "7-9-0", "6-10-0",
    ],
    2021: [
        "6-11-0", "10-7-0", "11-6-0", "7-10-0", "8-9-0", "13-4-0", "11-6-0", "9-8-0",
        "12-5-0", "9-8-0", "7-10-0", "12-5-0", "9-8-0", "9-8-0", "7-10-0", "4-13-0",
        "3-14-0", "4-13-0", "3-13-1", "13-4-0", "5-12-0", "10-7-0", "10-7-0", "12-5-0",
        "8-9-0", "9-8-0", "7-10-0", "9-7-1", "4-13-0", "12-5-0", "8-9-0", "10-7-0",
    ],
    2022: [
        "3-14-0", "12-4-0", "13-3-0", "5-12-0", "7-10-0", "8-9-0", "4-13-0", "10-7-0",
        "14-3-0", "4-12-1", "8-8-1", "12-5-0", "9-8-0", "14-3-0", "7-10-0", "9-7-1",
        "9-8-0", "7-10-0", "9-8-0", "8-9-0", "7-10-0", "8-9-0", "6-11-0", "5-12-0",
        "10-7-0", "7-10-0", "9-8-0", "9-8-0", "3-13-1", "7-10-0", "13-4-0", "13-4-0",
    ],
    2023: [
        "7-10-0", "9-8-0", "11-6-0", "8-9-0", "11-6-0", "9-8-0", "4-13-0", "5-12-0",
        "11-6-0", "9-8-0", "4-13-0", "12-5-0", "11-6-0", "11-6-0", "7-10-0", "6-11-0",
        "9-8-0", "7-10-0", "12-5-0", "9-8-0", "2-15-0", "4-13-0", "8-9-0", "10-7-0",
        "13-4-0", "9-8-0", "9-8-0", "10-7-0", "10-7-0", "6-11-0", "7-10-0", "12-5-0",
    ],
    2024: [
        "5-12-0", "9-8-0", "13-4-0", "10-7-0", "3-14-0", "10-7-0", "8-9-0", "11-6-0",
        "15-2-0", "8-9-0", "12-5-0", "7-10-0", "8-9-0", "14-3-0", "8-9-0", "3-14-0",
        "4-13-0", "5-12-0", "15-2-0", "11-6-0", "5-12-0", "4-13-0", "4-13-0", "10-7-0",
        "12-5-0", "5-12-0", "10-7-0", "10-7-0", "10-7-0", "3-14-0", "14-3-0", "6-11-0",
    ],
    2025: [
        "11-6-0", "6-11-0", "12-5-0", "14-3-0", "5-12-0", "8-9-0", "3-14-0", "11-6-0",
        "6-11-0", "8-9-0", "5-12-0", "7-9-1", "7-10-0", "11-6-0", "8-9-0", "4-13-0",
        "13-4-0", "3-14-0", "9-8-0", "9-7-1", "8-9-0", "14-3-0", "3-14-0", "12-5-0",
        "8-9-0", "6-11-0", "14-3-0", "10-7-0", "12-5-0", "3-14-0", "9-8-0", "12-5-0",
    ],
}


# =============================================================================
# 2. DATA PREPARATION
# =============================================================================
@st.cache_data
def build_standings() -> pd.DataFrame:
    rows = []
    for season, records in STANDINGS.items():
        for team, rec in zip(TEAM_NAMES, records):
            w, l, t = (int(x) for x in rec.split("-"))
            games = w + l + t
            rows.append({"team": team, "season": season, "wins": w, "losses": l, "ties": t,
                         "record": rec if t else f"{w}-{l}",
                         "win_pct": (w + 0.5 * t) / games})
    return pd.DataFrame(rows)


def to_nickname(team_str: str):
    """'NYJ/GB' -> 'Jets' (per TRADED_CONTRACT_TEAM_INDEX); 'Chiefs' -> 'Chiefs'."""
    if team_str in TEAM_NAMES:
        return team_str
    return ABBR_TO_NICKNAME.get(team_str.split("/")[TRADED_CONTRACT_TEAM_INDEX])


@st.cache_data(show_spinner="Reading contracts...")
def read_contracts(source) -> pd.DataFrame:
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    return pd.read_parquet(source, columns=LOAD_COLS)


@st.cache_data(show_spinner="Building team-season spending tables...")
def build_active_contracts(raw: pd.DataFrame, standings: pd.DataFrame) -> pd.DataFrame:
    """One row per player per season, for contracts that were in force that season.

    A contract signed in `year_signed` with `years` years is active from
    year_signed to year_signed + years - 1. If a player has two contracts in the
    same season (e.g. an extension), only the newest one is counted.
    """
    c = raw.dropna(subset=["team", "position", "apy_cap_pct", "otc_id", "year_signed"]).copy()
    c = c[c["year_signed"].between(1990, LAST_SEASON)]          # drops year_signed == 0
    c = c[c["position"].isin(POSITIONS)]
    c["team"] = c["team"].map(to_nickname)
    c = c.dropna(subset=["team"])
    c["years"] = c["years"].fillna(1).clip(1, 10).astype(int)

    c = c.reset_index(drop=True)
    e = c.loc[c.index.repeat(c["years"])].copy()
    e["season"] = e["year_signed"].astype(int) + e.groupby(level=0).cumcount()
    e = e[e["season"].between(FIRST_SEASON, LAST_SEASON)]

    e = (e.sort_values(["otc_id", "season", "year_signed", "apy"],
                       ascending=[True, True, False, False])
          .drop_duplicates(["otc_id", "season"]))
    # `apy_cap_pct` is measured against the cap in the year a contract was SIGNED, which
    # overstates old deals as the cap grows. Re-measure each contract against the cap of the
    # season it is being counted in. The cap for each year is recovered from the data itself
    # (apy / apy_cap_pct on large contracts), and matches the published caps.
    big = raw[(raw["apy_cap_pct"] >= 0.05) & raw["year_signed"].between(2010, LAST_SEASON)]
    cap_by_year = (big["apy"] / big["apy_cap_pct"]).groupby(big["year_signed"]).median()
    e["cap_pct"] = e["apy"] / e["season"].map(cap_by_year) * 100   # work in "% of that season's cap"
    e = e.dropna(subset=["cap_pct"])

    # The data also holds players who were cut, traded or on the practice squad (a team can show
    # 100+ contracts in a season). A team can only roster 53, so keep its 53 largest.
    e = (e.sort_values(["team", "season", "apy", "year_signed"], ascending=[True, True, False, False])
          .groupby(["team", "season"]).head(ROSTER_LIMIT))
    e = e.merge(standings[["team", "season", "win_pct", "record"]], on=["team", "season"], how="inner")
    return e[["player", "position", "team", "season", "year_signed", "years",
              "apy", "cap_pct", "win_pct", "record"]].reset_index(drop=True)


@st.cache_data
def build_team_seasons(active: pd.DataFrame, standings: pd.DataFrame) -> pd.DataFrame:
    """One row per team-season: win %, % of cap by position, total and top-10 spend."""
    cap = (active.pivot_table(index=["team", "season"], columns="position", values="cap_pct",
                              aggfunc="sum", fill_value=0.0)
                 .reindex(columns=POSITIONS, fill_value=0.0))
    ts = standings.set_index(["team", "season"]).join(cap, how="left")
    ts[POSITIONS] = ts[POSITIONS].fillna(0.0)
    ts["total_cap"] = ts[POSITIONS].sum(axis=1)
    top10 = (active.sort_values("cap_pct", ascending=False)
                   .groupby(["team", "season"]).head(10)
                   .groupby(["team", "season"])["cap_pct"].sum())
    ts["top10_cap"] = top10
    ts["top10_cap"] = ts["top10_cap"].fillna(0.0)
    return ts.reset_index()


# =============================================================================
# 3. ANALYSIS HELPERS
# =============================================================================
def welch_t(a: pd.Series, b: pd.Series) -> float:
    """How many 'standard errors' apart two averages are (|t| >= 2 is a meaningful gap)."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else np.nan


def elite_position_table(ts: pd.DataFrame, active: pd.DataFrame, elite_pct: float) -> pd.DataFrame:
    """Q1a: for each position, what do elite contracts cost and what do they buy?"""
    elite = active[active["cap_pct"] >= elite_pct]
    spend = elite.groupby(["team", "season", "position"])["cap_pct"].sum().unstack("position")
    joined = ts.set_index(["team", "season"])[["win_pct"]].join(spend)
    rows = []
    for pos in POSITIONS:
        if pos not in joined.columns:
            continue
        has = joined[pos].notna()
        with_, without = joined[has], joined[~has]
        if len(with_) == 0:
            continue
        rows.append({
            "position": pos,
            "team_seasons_with_elite": int(has.sum()),
            "avg_elite_spend": with_[pos].mean(),
            "win_with": with_["win_pct"].mean() * 100,
            "win_without": without["win_pct"].mean() * 100 if len(without) else np.nan,
            "lift": (with_["win_pct"].mean() - without["win_pct"].mean()) * 100 if len(without) else np.nan,
            "t_stat": welch_t(with_["win_pct"], without["win_pct"]),
            "corr": joined[pos].fillna(0).corr(joined["win_pct"]),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    ok = out["team_seasons_with_elite"] >= MIN_SAMPLE
    spend_mid, lift_mid = out.loc[ok, "avg_elite_spend"].median(), out.loc[ok, "lift"].median()

    def verdict(r):
        if r["team_seasons_with_elite"] < MIN_SAMPLE:
            return "Too few cases"
        hi_spend, hi_lift = r["avg_elite_spend"] >= spend_mid, r["lift"] >= lift_mid
        if hi_spend and not hi_lift:
            return "Overvalued"
        if not hi_spend and hi_lift:
            return "Undervalued"
        return "Worth the price" if hi_spend else "Cheap, small payoff"

    out["verdict"] = out.apply(verdict, axis=1)
    out["meaningful"] = np.where(out["t_stat"].abs() >= 2, "Yes", "No")
    out.attrs["spend_mid"], out.attrs["lift_mid"] = spend_mid, lift_mid
    return out


def budget_position_table(active: pd.DataFrame, ts: pd.DataFrame, lo: float, hi: float,
                          win_thr: float) -> pd.DataFrame:
    """Q1b: where do winning teams find low-salary contributors?"""
    b = active[(active["cap_pct"] >= lo) & (active["cap_pct"] <= hi)].copy()
    b["winner"] = b["win_pct"] >= win_thr
    n_win = int((ts["win_pct"] >= win_thr).sum())
    n_other = int((ts["win_pct"] < win_thr).sum())
    counts = b.groupby(["position", "winner"]).size().unstack(fill_value=0)
    for col in (True, False):
        if col not in counts.columns:
            counts[col] = 0
    counts = counts.reindex(POSITIONS, fill_value=0)
    out = pd.DataFrame({
        "position": counts.index,
        "per_winner": counts[True].values / max(n_win, 1),
        "per_other": counts[False].values / max(n_other, 1),
        "share_winner": counts[True].values / max(counts[True].sum(), 1) * 100,
        "share_other": counts[False].values / max(counts[False].sum(), 1) * 100,
        "n_winner_contracts": counts[True].values,
    })
    out["over_index"] = (out["share_winner"] / out["share_other"].replace(0, np.nan) - 1) * 100

    # Is the gap bigger than year-to-year noise? Compare budget players per team-season.
    per_ts = (b.groupby(["team", "season", "position"]).size().unstack("position")
                .reindex(columns=POSITIONS).fillna(0))
    flags = ts.set_index(["team", "season"])["win_pct"].ge(win_thr)
    per_ts = per_ts.reindex(flags.index).fillna(0)
    out["t_stat"] = [welch_t(per_ts.loc[flags, p], per_ts.loc[~flags, p]) for p in POSITIONS]
    out["meaningful"] = np.where(out["t_stat"].abs() >= 2, "Yes", "No")
    return out


def fit_line(x: pd.Series, y: pd.Series) -> dict:
    """Correlation (r), R-squared, and the slope: win-% points gained per +1 point of cap."""
    r = x.corr(y)
    slope = np.polyfit(x, y * 100, 1)[0]
    return {"r": r, "r2": r ** 2, "rho": x.rank().corr(y.rank()), "slope": slope, "n": len(x)}


def pct(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}%"


def win_label(v: float) -> str:
    return f"{v:.3f}".lstrip("0")


# =============================================================================
# 4. LOAD DATA
# =============================================================================
def find_data_file():
    here = Path(__file__).resolve().parent
    for folder in (here, here / "data"):
        for name in DATA_FILES:
            if (folder / name).exists():
                return folder / name
    return None


data_path = find_data_file()
if data_path is not None:
    raw = read_contracts(str(data_path))
else:
    st.title("🏈 NFL Cap Allocation & Winning")
    st.warning("Could not find `historical_contracts.parquet` next to app.py. "
               "Add it to your GitHub repo, or upload it below for this session.")
    uploaded = st.file_uploader("Upload historical_contracts.parquet", type="parquet")
    if uploaded is None:
        st.stop()
    raw = read_contracts(uploaded.getvalue())

standings = build_standings()
active_all = build_active_contracts(raw, standings)
ts_all = build_team_seasons(active_all, standings)

# =============================================================================
# 5. SIDEBAR SETTINGS
# =============================================================================
with st.sidebar:
    st.header("Settings")
    season_range = st.slider("Seasons", FIRST_SEASON, LAST_SEASON, (FIRST_SEASON, LAST_SEASON))
    st.caption("Q1 to Q3 use these settings.")
    elite_pct = st.slider("Elite contract: at least this % of the cap", 1.0, 10.0, 5.0, 0.5)
    budget_hi = st.slider("Budget contract: at most this % of the cap", 0.5, 4.0, 2.0, 0.25)
    budget_lo = st.slider("Budget contract: at least this % of the cap", 0.0, 1.0, 0.0, 0.1,
                          help="Raise this to ignore minimum-salary roster filler "
                               "(most of a roster costs under 0.5% of the cap each).")
    win_thr = st.slider("Successful season: win % of at least", 0.50, 0.80, 0.60, 0.01)
    st.divider()
    st.caption("Spending = a contract's average yearly value divided by that season's salary cap, "
               "counted in every season the contract is active.")

in_range = lambda df: df[df["season"].between(*season_range)]
active, ts = in_range(active_all), in_range(ts_all)

st.title("🏈 NFL Cap Allocation & Winning")
st.caption(f"Seasons {season_range[0]} to {season_range[1]}  |  32 teams  |  "
           f"{len(ts)} team-seasons  |  {len(active):,} player-seasons of contract spending")

tab_eda, tab_q1, tab_q2, tab_q3 = st.tabs(
    ["📊 Explore (EDA)", "1️⃣ Over/undervalued positions", "2️⃣ Does spending = winning?",
     f"3️⃣ What {win_thr:.0%}+ teams share"])

# =============================================================================
# 6. EDA
# =============================================================================
with tab_eda:
    st.subheader("Spending breakdown by position")
    c1, c2, _ = st.columns([1, 1, 2])
    team = c1.selectbox("Team", sorted(ts_all["team"].unique()),
                        index=sorted(ts_all["team"].unique()).index("Chiefs"))
    season = c2.selectbox("Season", sorted(ts_all["season"].unique(), reverse=True))

    row = ts_all[(ts_all["team"] == team) & (ts_all["season"] == season)].iloc[0]
    league = ts_all[ts_all["season"] == season][POSITIONS].mean()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Record", row["record"])
    m2.metric("Win %", win_label(row["win_pct"]))
    m3.metric("Contract value (% of cap)", pct(row["total_cap"]),
              delta=f"{row['total_cap'] - ts_all[ts_all['season'] == season]['total_cap'].mean():+.1f} pts vs league",
              delta_color="off")
    top_pos = row[POSITIONS].astype(float).idxmax()
    m4.metric("Biggest position", top_pos, delta=pct(row[top_pos]), delta_color="off")

    breakdown = pd.DataFrame({"position": POSITIONS, "team": row[POSITIONS].astype(float).values,
                              "league_avg": league.values})
    breakdown["unit"] = breakdown["position"].map(UNIT)
    base = alt.Chart(breakdown).encode(x=alt.X("position:N", sort=POSITIONS, title=None,
                                               axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar().encode(
        y=alt.Y("team:Q", title="% of salary cap"),
        color=alt.Color("unit:N", scale=UNIT_COLORS, title=None),
        tooltip=[alt.Tooltip("position:N"), alt.Tooltip("team:Q", title=f"{team} % of cap", format=".2f"),
                 alt.Tooltip("league_avg:Q", title="League avg %", format=".2f")])
    ticks = base.mark_tick(color="black", thickness=3, size=26).encode(y="league_avg:Q")
    st.altair_chart((bars + ticks).properties(height=360,
                    title=f"{season} {team}: % of cap by position (black tick = league average)"))

    st.markdown("**Biggest contracts that year**")
    top_contracts = (active_all[(active_all["team"] == team) & (active_all["season"] == season)]
                     .nlargest(8, "cap_pct")[["player", "position", "apy", "cap_pct", "year_signed", "years"]])
    st.dataframe(top_contracts, hide_index=True, column_config={
        "player": "Player", "position": "Pos",
        "apy": st.column_config.NumberColumn("Avg per year ($M)", format="$%.1f"),
        "cap_pct": st.column_config.NumberColumn("% of cap", format="%.1f%%"),
        "year_signed": st.column_config.NumberColumn("Signed", format="%d"),
        "years": st.column_config.NumberColumn("Years", format="%d")})

    st.divider()
    st.subheader("How league-wide spending by position has changed")
    chosen = st.multiselect("Positions", POSITIONS, default=["QB", "WR", "ED", "IDL", "CB", "LT"])
    if chosen:
        trend = (ts_all.groupby("season")[chosen].mean().reset_index()
                 .melt("season", var_name="position", value_name="avg_cap_pct"))
        st.altair_chart(alt.Chart(trend).mark_line(point=True).encode(
            x=alt.X("season:O", title=None), y=alt.Y("avg_cap_pct:Q", title="Avg % of cap per team"),
            color=alt.Color("position:N", sort=chosen),
            tooltip=["season:O", "position:N", alt.Tooltip("avg_cap_pct:Q", format=".2f")]
        ).properties(height=320))

    with st.expander("How the numbers are built (read this once)"):
        st.markdown(f"""
- **Contracts** come from OverTheCap (`historical_contracts.parquet`). A contract counts toward every season it is active.
- **Spending** is each contract's average yearly value divided by that season's salary cap, summed by team, season and position. It approximates real cap hits. It does not capture cuts, restructures or dead money, and players who left a team mid-contract can still count for it, so team totals can add up to more than 100%. Use totals to compare teams, not as an exact payroll.
- **Only each team's {ROSTER_LIMIT} largest contracts per season are counted** (the roster limit), so released and practice-squad deals don't inflate totals.
- **If a player has two contracts in one season** (like an extension), only the newest counts. **Traded contracts** (stored like `NYJ/GB`) are credited to one team, the {'first' if TRADED_CONTRACT_TEAM_INDEX == 0 else 'last'} one listed.
- **Coverage is thinner in 2016** (about 47 players per team vs about 60 later), so total-spend numbers for 2016 run a bit low. Q2 compares each team to its own season's average to take care of this.
- **Win %** = (wins + half of ties) / games played, regular season only.
        """)

# =============================================================================
# 7. QUESTION 1
# =============================================================================
with tab_q1:
    st.header("Which positions are overvalued or undervalued?")

    # ---- Part A ----
    st.subheader("A. What does elite spending buy?")
    st.markdown(f"""
**How to read this:** an *elite* contract is one worth **{elite_pct:g}% of the cap or more**. For each position
we ask two things. (1) How much of the cap do teams spend on their elite players there? (2) Do teams that
have an elite player there win more than teams that don't? A position is **overvalued** when teams pay a lot
but win-% barely moves, and **undervalued** when it's cheap but teams that pay for it win more.
""")
    et = elite_position_table(ts, active, elite_pct)
    if et.empty:
        st.info("No contracts meet the elite threshold with these settings.")
    else:
        plot = et[et["verdict"] != "Too few cases"].copy()
        spend_mid, lift_mid = et.attrs["spend_mid"], et.attrs["lift_mid"]
        colors = alt.Scale(domain=["Overvalued", "Undervalued", "Worth the price", "Cheap, small payoff"],
                           range=["#d62728", "#2ca02c", "#1f77b4", "#9e9e9e"])
        pts = alt.Chart(plot).mark_circle(opacity=0.85).encode(
            x=alt.X("avg_elite_spend:Q", title="Average cap spent on an elite player there (% of cap)"),
            y=alt.Y("lift:Q", title="Win % gain for teams that have one (points)"),
            size=alt.Size("team_seasons_with_elite:Q", legend=None, scale=alt.Scale(range=[80, 900])),
            color=alt.Color("verdict:N", scale=colors, title=None),
            tooltip=[alt.Tooltip("position:N"), alt.Tooltip("verdict:N"),
                     alt.Tooltip("avg_elite_spend:Q", title="Avg elite spend %", format=".1f"),
                     alt.Tooltip("win_with:Q", title="Win % with elite", format=".1f"),
                     alt.Tooltip("win_without:Q", title="Win % without", format=".1f"),
                     alt.Tooltip("lift:Q", title="Gain (pts)", format=".1f"),
                     alt.Tooltip("team_seasons_with_elite:Q", title="Team-seasons")])
        labels = alt.Chart(plot).mark_text(dy=-16, fontWeight="bold").encode(
            x="avg_elite_spend:Q", y="lift:Q", text="position:N")
        vline = alt.Chart(pd.DataFrame({"x": [spend_mid]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
        hline = alt.Chart(pd.DataFrame({"y": [lift_mid]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((vline + hline + pts + labels).properties(height=430,
                        title="Cost of elite players vs. what they add to winning (dashed lines = typical position)"))
        st.caption("Bottom-right = expensive and doesn't move wins much (overvalued). "
                   "Top-left = cheap and teams that pay for it win more (undervalued). "
                   "Bubble size = how many team-seasons had an elite player there.")

        table = plot.sort_values("lift", ascending=False)[[
            "position", "verdict", "avg_elite_spend", "team_seasons_with_elite",
            "win_with", "win_without", "lift", "meaningful"]]
        st.dataframe(table, hide_index=True, column_config={
            "position": "Position", "verdict": "Verdict",
            "avg_elite_spend": st.column_config.NumberColumn("Avg elite spend (% of cap)", format="%.1f%%"),
            "team_seasons_with_elite": st.column_config.NumberColumn("Team-seasons with elite", format="%d"),
            "win_with": st.column_config.NumberColumn("Win % with elite", format="%.1f%%"),
            "win_without": st.column_config.NumberColumn("Win % without", format="%.1f%%"),
            "lift": st.column_config.NumberColumn("Gain (pts)", format="%+.1f"),
            "meaningful": st.column_config.TextColumn("Gap is real?", help="Yes = the gap is large compared with normal year-to-year noise (|t| >= 2).")})
        st.caption("'Gap is real?' = Yes means the win-% difference is big enough that it's unlikely to be luck. "
                   "Positions with fewer than 15 team-seasons are left out. This shows association, not proof of cause: "
                   "good teams may simply have more money to spend.")

        st.markdown("**Look closer at one position**")
        pos_pick = st.selectbox("Position", plot.sort_values("avg_elite_spend", ascending=False)["position"].tolist())
        rowp = et[et["position"] == pos_pick].iloc[0]
        st.markdown(f"Teams with an elite **{pos_pick}** spend on average **{pct(rowp['avg_elite_spend'])}** of the cap on him "
                    f"and win **{rowp['win_with']:.1f}%** of games, versus **{rowp['win_without']:.1f}%** for teams without one "
                    f"(a gap of {rowp['lift']:+.1f} points).")
        elite_pos = (active[(active["cap_pct"] >= elite_pct) & (active["position"] == pos_pick)]
                     .groupby(["team", "season"]).agg(spend=("cap_pct", "sum"), win_pct=("win_pct", "first")).reset_index())
        enc = alt.Chart(elite_pos).encode(
            x=alt.X("spend:Q", title=f"Elite {pos_pick} spend (% of cap)"),
            y=alt.Y("win_pct:Q", title="Team win %", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])))
        sc = enc.mark_circle(size=70, opacity=0.7).encode(
            tooltip=["team:N", "season:O", alt.Tooltip("spend:Q", format=".1f"), alt.Tooltip("win_pct:Q", format=".3f")])
        trend_line = enc.transform_regression("spend", "win_pct").mark_line(color="red")
        st.altair_chart((sc + trend_line).properties(height=320))

    st.divider()

    # ---- Part B ----
    st.subheader("B. Where do winning teams find low-salary players?")
    lo_txt = f"{budget_lo:g}% to " if budget_lo > 0 else "up to "
    st.markdown(f"""
**How to read this:** a *budget* player is on a contract worth **{lo_txt}{budget_hi:g}% of the cap**.
We count budget players at each position on **winning teams** (win % of {win_thr:.0%} or more) and on all other teams.
If winners lean on a position more than other teams do, that's where they find cheap value.
An index of **+20%** means winners get 20% more of their budget players from that position than other teams do.
""")
    bt = budget_position_table(active, ts, budget_lo, budget_hi, win_thr)
    if bt["n_winner_contracts"].sum() == 0:
        st.info("No budget contracts on winning teams with these settings.")
    else:
        bt_plot = bt[bt["n_winner_contracts"] >= 30].copy()
        bt_plot["direction"] = np.where(bt_plot["over_index"] >= 0, "Winners lean on it", "Winners use it less")
        bars = alt.Chart(bt_plot).mark_bar().encode(
            x=alt.X("position:N", sort=alt.EncodingSortField("over_index", order="descending"), title=None,
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("over_index:Q", title="Winners vs. other teams (index, %)"),
            color=alt.Color("direction:N", title=None, scale=alt.Scale(
                domain=["Winners lean on it", "Winners use it less"], range=["#2ca02c", "#9e9e9e"])),
            tooltip=["position:N", alt.Tooltip("over_index:Q", format="+.0f", title="Index %"),
                     alt.Tooltip("per_winner:Q", format=".2f", title="Budget players per winning team"),
                     alt.Tooltip("per_other:Q", format=".2f", title="Budget players per other team")])
        st.altair_chart(bars.properties(height=340, title="Where winning teams over- or under-use budget players"))

        top3 = bt_plot.nlargest(3, "over_index")
        clear = bt_plot[(bt_plot["meaningful"] == "Yes") & (bt_plot["over_index"] > 0)]
        top_txt = ", ".join(f"**{r.position}** ({r.over_index:+.0f}%)" for r in top3.itertuples())
        if clear.empty:
            st.info(f"No position clearly stands out. Winners find their budget players in almost the same places as everyone "
                    f"else. Largest leans (not statistically clear): {top_txt}.")
        else:
            st.success("Winners clearly lean on budget players at: " +
                       ", ".join(f"**{r.position}** ({r.over_index:+.0f}%)" for r in clear.itertuples()))
        st.dataframe(bt_plot.sort_values("over_index", ascending=False)[
            ["position", "per_winner", "per_other", "share_winner", "share_other", "over_index", "meaningful"]],
            hide_index=True, column_config={
                "position": "Position",
                "per_winner": st.column_config.NumberColumn("Budget players per winning team", format="%.2f"),
                "per_other": st.column_config.NumberColumn("Budget players per other team", format="%.2f"),
                "share_winner": st.column_config.NumberColumn("Share of winners' budget players", format="%.1f%%"),
                "share_other": st.column_config.NumberColumn("Share of others' budget players", format="%.1f%%"),
                "over_index": st.column_config.NumberColumn("Index", format="%+.0f%%"),
                "meaningful": st.column_config.TextColumn("Gap is real?", help="Yes = bigger than normal year-to-year noise (|t| >= 2).")})
        st.caption("Tip: if the list is dominated by positions that simply have lots of roster spots (WR, CB), "
                   "raise the 'at least' slider in the sidebar to ignore minimum-salary filler.")

# =============================================================================
# 8. QUESTION 2
# =============================================================================
with tab_q2:
    st.header("Does spending = winning?")
    st.markdown("""
Each dot is one team in one season. We compare it with **that season's league average** so every year starts
level. Two ways to measure spending: **the total value of all its contracts (as % of the cap)**, and **only its 10 biggest contracts**
(a "top-heavy" team).
""")
    q2 = ts.copy()
    q2["total_vs_avg"] = q2["total_cap"] - q2.groupby("season")["total_cap"].transform("mean")
    q2["top10_vs_avg"] = q2["top10_cap"] - q2.groupby("season")["top10_cap"].transform("mean")
    measures = {"total": ("total_vs_avg", "Total contract value"), "top10": ("top10_vs_avg", "Top-10 contracts")}
    fits = {k: fit_line(q2[col], q2["win_pct"]) for k, (col, _) in measures.items()}

    cols = st.columns(2)
    for (k, (col, label)), box in zip(measures.items(), cols):
        f = fits[k]
        with box:
            st.metric(f"{label}: correlation (r)", f"{f['r']:.2f}",
                      delta=f"R² = {f['r2']:.2f}  |  +1 pt of cap = {f['slope']:+.1f} win-% pts", delta_color="off")
            enc = alt.Chart(q2).encode(
                x=alt.X(f"{col}:Q", title=f"{label}: points above/below league average"),
                y=alt.Y("win_pct:Q", title="Win %", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])))
            sc = enc.mark_circle(size=55, opacity=0.5).encode(
                tooltip=["team:N", "season:O", "record:N", alt.Tooltip(f"{col}:Q", format="+.1f", title="vs avg")])
            line = enc.transform_regression(col, "win_pct").mark_line(color="red", size=3)
            st.altair_chart((sc + line).properties(height=340))

    strongest = max(fits.values(), key=lambda f: abs(f["r"]))
    r2 = strongest["r2"]
    st.info(f"**Plain-English answer:** spending and winning are linked, but loosely. "
            f"Even the better measure explains only about **{r2:.0%}** of the differences in win %. "
            f"The other ~{1 - r2:.0%} comes from things money doesn't directly buy: quarterback play, coaching, "
            f"injuries, schedule and luck.")
    st.caption("r runs from -1 to +1. Near 0 = no link. 0.3 = a modest link. R² = the share of win-% differences the line explains.")

    st.divider()
    st.subheader("Who spends and who wins?")
    metric_key = st.radio("Spending measure", list(measures), format_func=lambda k: measures[k][1], horizontal=True)
    mcol = {"total": "total_cap", "top10": "top10_cap"}[metric_key]
    left, right = st.columns(2)

    team_avg = ts.groupby("team").agg(spend=(mcol, "mean"), win=("win_pct", "mean")).reset_index()
    tenc = alt.Chart(team_avg).encode(
        x=alt.X("spend:Q", title="Average spend (% of cap)", scale=alt.Scale(zero=False)),
        y=alt.Y("win:Q", title="Average win %", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)))
    tdots = tenc.mark_circle(size=90, color="#1f77b4").encode(
        tooltip=["team:N", alt.Tooltip("spend:Q", format=".1f"), alt.Tooltip("win:Q", format=".3f")])
    tlabels = tenc.mark_text(dy=-10, fontSize=11).encode(text="team:N")
    left.altair_chart((tdots + tlabels + tenc.transform_regression("spend", "win").mark_line(color="red"))
                      .properties(height=420, title="Team averages over the period"))

    q2["quartile"] = q2.groupby("season")[mcol].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Lowest 25%", "Lower-mid", "Upper-mid", "Highest 25%"]).astype(str))
    qbar = q2.groupby("quartile")["win_pct"].mean().reset_index()
    qchart = alt.Chart(qbar).mark_bar(color="#1f77b4").encode(
        x=alt.X("quartile:N", sort=["Lowest 25%", "Lower-mid", "Upper-mid", "Highest 25%"], title="Spending rank within its season",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("win_pct:Q", title="Average win %", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.3, 0.7])),
        tooltip=["quartile:N", alt.Tooltip("win_pct:Q", format=".3f")])
    qtext = qchart.mark_text(dy=-8).encode(text=alt.Text("win_pct:Q", format=".3f"))
    right.altair_chart((qchart + qtext + alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q"))
                       .properties(height=420, title="Win % by spending group"))

    with st.expander("Team table"):
        st.dataframe(team_avg.sort_values("spend", ascending=False), hide_index=True, column_config={
            "team": "Team", "spend": st.column_config.NumberColumn("Avg spend (% of cap)", format="%.1f%%"),
            "win": st.column_config.NumberColumn("Avg win %", format="%.3f")})

# =============================================================================
# 9. QUESTION 3
# =============================================================================
with tab_q3:
    st.header(f"What do teams that win {win_thr:.0%}+ of their games have in common?")
    winners = ts[ts["win_pct"] >= win_thr].copy()
    others = ts[ts["win_pct"] < win_thr]
    if winners.empty:
        st.info("No team-seasons reach that win % in the selected seasons.")
    else:
        st.markdown(f"""
Each row is a team-season that won **{win_thr:.0%} or more** ({len(winners)} of {len(ts)} team-seasons).
Each column is a position. The number is the **% of the cap** spent there.
**Darker = that team spent more at that position, compared with the other winning teams** (colors are scaled within each column,
so QB doesn't wash out the smaller positions).
""")
        sort_by = st.radio("Sort rows by", ["Win % (high to low)", "Season (newest first)", "Team (A to Z)"], horizontal=True)
        winners["label"] = winners.apply(lambda r: f"{r['season']} {r['team']} ({win_label(r['win_pct'])})", axis=1)
        order = {"Win % (high to low)": winners.sort_values(["win_pct", "season"], ascending=[False, False]),
                 "Season (newest first)": winners.sort_values(["season", "win_pct"], ascending=[False, False]),
                 "Team (A to Z)": winners.sort_values(["team", "season"], ascending=[True, False])}[sort_by]
        label_order = order["label"].tolist()

        long = winners.melt(id_vars=["label"], value_vars=POSITIONS, var_name="position", value_name="cap_pct")
        grp = long.groupby("position")["cap_pct"]
        span = (grp.transform("max") - grp.transform("min")).replace(0, np.nan)
        long["shade"] = ((long["cap_pct"] - grp.transform("min")) / span).fillna(0)
        long["avg"] = grp.transform("mean")

        base = alt.Chart(long).encode(
            x=alt.X("position:N", sort=POSITIONS, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("label:N", sort=label_order, title=None))
        rect = base.mark_rect(stroke="white", strokeWidth=0.5).encode(
            color=alt.Color("shade:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None),
            tooltip=[alt.Tooltip("label:N", title="Team-season"), alt.Tooltip("position:N"),
                     alt.Tooltip("cap_pct:Q", title="% of cap", format=".2f"),
                     alt.Tooltip("avg:Q", title="Avg of winning teams", format=".2f")])
        text = base.mark_text(fontSize=10).encode(
            text=alt.Text("cap_pct:Q", format=".1f"),
            color=alt.condition(alt.datum.shade > 0.55, alt.value("white"), alt.value("black")))
        st.altair_chart((rect + text).properties(height=max(300, 17 * len(label_order)), width="container"))
        st.caption("Row label = season, team, win %. Cell = % of the cap spent at that position. "
                   "Hover for exact values. Scroll down for the shared patterns.")

        st.subheader("Shared patterns")
        comp = pd.DataFrame({"position": POSITIONS,
                             "winners": winners[POSITIONS].mean().values,
                             "others": others[POSITIONS].mean().values})
        comp["diff"] = comp["winners"] - comp["others"]
        league_median = ts[POSITIONS].median()
        comp["share_above_median"] = [(winners[p] > league_median[p]).mean() * 100 for p in POSITIONS]
        up, down = comp.nlargest(3, "diff"), comp.nsmallest(3, "diff")
        k1, k2, k3 = st.columns(3)
        k1.metric("Winning team-seasons", f"{len(winners)}", delta=f"{len(winners) / len(ts):.0%} of all", delta_color="off")
        k2.metric("Avg total contract value", pct(winners["total_cap"].mean()),
                  delta=f"{winners['total_cap'].mean() - others['total_cap'].mean():+.1f} pts vs other teams", delta_color="off")
        k3.metric("Avg top-10 contracts", pct(winners["top10_cap"].mean()),
                  delta=f"{winners['top10_cap'].mean() - others['top10_cap'].mean():+.1f} pts vs other teams", delta_color="off")
        st.markdown("Winners spend **more** than other teams at: " +
                    ", ".join(f"**{r.position}** ({r.diff:+.1f} pts)" for r in up.itertuples()) +
                    ". They spend **less** at: " +
                    ", ".join(f"**{r.position}** ({r.diff:+.1f} pts)" for r in down.itertuples()) + ".")
        cmp_chart = alt.Chart(comp).mark_bar().encode(
            x=alt.X("position:N", sort=POSITIONS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("diff:Q", title="Winners minus other teams (% of cap)"),
            color=alt.condition(alt.datum.diff > 0, alt.value("#1f77b4"), alt.value("#d62728")),
            tooltip=["position:N", alt.Tooltip("winners:Q", format=".2f", title="Winners avg %"),
                     alt.Tooltip("others:Q", format=".2f", title="Other teams avg %"),
                     alt.Tooltip("diff:Q", format="+.2f"), alt.Tooltip("share_above_median:Q", format=".0f", title="% of winners above league median")])
        st.altair_chart(cmp_chart.properties(height=300, title="How winners' spending differs from everyone else's"))
        st.dataframe(comp[["position", "winners", "others", "diff", "share_above_median"]], hide_index=True, column_config={
            "position": "Position",
            "winners": st.column_config.NumberColumn("Winners avg (% of cap)", format="%.2f%%"),
            "others": st.column_config.NumberColumn("Other teams avg (% of cap)", format="%.2f%%"),
            "diff": st.column_config.NumberColumn("Difference (pts)", format="%+.2f"),
            "share_above_median": st.column_config.NumberColumn("Winners above league median", format="%.0f%%",
                                                                help="Share of winning team-seasons that spent more than the league's median team at this position.")})
