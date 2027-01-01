import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ===========================================================================
# PAGE CONFIGURATION
# ===========================================================================
st.set_page_config(
    page_title="Digital Engagement Risk Dashboard",
    page_icon=None,
    layout="wide",
)

# ---------------------------------------------------------------------------
# COLOUR PALETTE
# We use the Okabe-Ito colour-blind-safe palette (Okabe & Ito, 2008), a
# peer-reviewed set of colours chosen so that all common forms of colour
# blindness (deuteranopia, protanopia, tritanopia) can still distinguish
# every colour used. These are also deliberately muted rather than pure,
# saturated red/blue, which reads as calmer and more professional on a
# dashboard intended for daily operational use, not a slide.
# ---------------------------------------------------------------------------
COLOR_BASE = "#0072B2"   # muted blue   = general customer base / low risk
COLOR_RISK = "#D55E00"   # vermillion   = high risk (not pure red, safe alongside blue/green)
COLOR_MED = "#E69F00"    # muted orange = medium risk
COLOR_NEUTRAL = "#333333"

st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #F5F6F8;
        border: 1px solid #E0E0E0;
        border-radius: 8px;
        padding: 12px 14px 8px 14px;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.85rem; color: #555555; }
    h1, h2, h3 { color: #1F2A44; }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# DATA LOADING
# ===========================================================================
CANDIDATE_DIRS = ["", "./data/", "/mnt/user-data/uploads/"]

def find_file(filename):
    for d in CANDIDATE_DIRS:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

@st.cache_data(show_spinner="Loading customer and infrastructure data...")
def load_data():
    consumers_path = find_file("consumers.csv")
    infra_path = find_file("infrastructure.csv")
    if consumers_path is None or infra_path is None:
        return None, None
    consumers = pd.read_csv(consumers_path, low_memory=False)
    infra = pd.read_csv(infra_path)
    return consumers, infra

consumers_raw, infra_raw = load_data()

if consumers_raw is None:
    st.error(
        "Could not find consumers.csv and infrastructure.csv. "
        "Place both files in the same folder as this app (or in a 'data' subfolder) and restart."
    )
    st.stop()

# Irish individual consumers only
df = consumers_raw[
    (consumers_raw["profile_type"] == "Consumer") & (consumers_raw["country"] == "IE")
].copy()
infra_ie = infra_raw[infra_raw["jurisdiction"] == "IE"].copy()

FEATURES = ["age_band", "segment", "income_band", "region",
            "account_tenure_months", "primary_channel", "primary_instrument"]
CATEGORICAL_COLS = ["age_band", "segment", "income_band", "region",
                     "primary_channel", "primary_instrument"]
TARGET = "digital_adoption_score"

# ---------------------------------------
# Display labels
# ---------------------------------------

AGE_LABELS = {
    "18_24": "18–24",
    "25_34": "25–34",
    "35_44": "35–44",
    "45_54": "45–54",
    "55_64": "55–64",
    "65_74": "65–74",
    "75_Plus": "75+",
}

CHANNEL_LABELS = {
    "ATM": "ATM",
    "Branch": "Branch",
    "Contactless": "Contactless",
    "Mobile_App": "Mobile App",
    "POS_Terminal": "POS Terminal",
    "Web_Portal": "Web Portal",
    "Online_Portal": "Online Portal",
}

REGION_LABELS = {
    "Border": "Border",
    "Dublin": "Dublin",
    "Mid_East": "Mid East",
    "Mid_West": "Mid West",
    "Midlands": "Midlands",
    "Northern_and_Western": "Northern & Western",
    "South_East": "South East",
    "South_West": "South West",
    "West": "West",
}
# ===========================================================================
# PREDICTIVE MODEL
# ===========================================================================
@st.cache_resource(show_spinner="Training the Digital Engagement Risk model (first run only, ~10 seconds)...")
def train_model(data: pd.DataFrame):
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    preprocessor = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS)],
        remainder="passthrough",
    )
    model = HistGradientBoostingRegressor(max_depth=6, max_iter=200, learning_rate=0.1, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    r2 = r2_score(y_test, pipeline.predict(X_test))
    return pipeline, r2


pipeline, model_r2 = train_model(df)


def assign_risk_tier(score):
    """Turn a continuous 0-100 engagement score into a plain-language action tier.
    Same thresholds as the analysis notebook, so the dashboard and the report
    always tell the same story."""
    if score < 35:
        return "High"
    elif score < 55:
        return "Medium"
    else:
        return "Low"

# ===========================================================================
# DECISION 1
# ===========================================================================
def channel_action(primary_channel):
    if primary_channel == "Branch":
        return "In-branch assisted onboarding: flag for staff conversation at next branch visit"
    elif primary_channel == "ATM":
        return "Proactive outbound phone call (no natural staff touchpoint at ATM)"
    elif primary_channel == "POS_Terminal":
        return "Postal or phone outreach (transacts through merchants, not PSP channels)"
    else:  # Web_Portal or other
        return "Digital simplification prompt within online banking"

def recommended_action(risk_tier, primary_channel, region_is_stretched):
    if risk_tier != "High":
        if risk_tier == "Medium":
            return "Targeted digital-literacy communication next quarter"
        return "Routine quarterly portfolio review"
    base = channel_action(primary_channel)
    if region_is_stretched:
        base += " -- ESCALATE (region above national capacity benchmark)"
    return base

df["predicted_score"] = pipeline.predict(df[FEATURES])
df["risk_tier"] = df["predicted_score"].apply(assign_risk_tier)

# ===========================================================================
# DECISION 2
# ===========================================================================
region_summary = df.groupby("region").agg(
    n_customers=("profile_id", "count"),
    n_high_risk=("risk_tier", lambda s: (s == "High").sum()),
).reset_index()

region_infra = (
    infra_ie[infra_ie["channel_type"].isin(["Branch", "ATM"])]
    .groupby("county")
    .agg(access_points=("channel_id", "count"))
    .reset_index()
    .rename(columns={"county": "region"})
)

priority = region_summary.merge(region_infra, on="region", how="left")
priority["high_risk_per_access_point"] = (priority["n_high_risk"] / priority["access_points"]).round(1)
priority = priority.sort_values("high_risk_per_access_point", ascending=False).reset_index(drop=True)

national_ratio = priority["n_high_risk"].sum() / priority["access_points"].sum()
priority["above_national_average"] = priority["high_risk_per_access_point"] > national_ratio
stretched_regions = set(priority.loc[priority["above_national_average"], "region"])
df["region_is_stretched"] = df["region"].isin(stretched_regions)

# ===========================================================================
# DECISION 3
# ===========================================================================
df["risk_severity"] = (35 - df["predicted_score"]).clip(lower=0)
region_pressure_map = priority.set_index("region")["high_risk_per_access_point"]
df["region_pressure"] = df["region"].map(region_pressure_map)

def minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0

df["risk_severity_norm"] = minmax(df["risk_severity"])
df["region_pressure_norm"] = minmax(df["region_pressure"])
df["priority_index"] = 0.5 * df["risk_severity_norm"] + 0.5 * df["region_pressure_norm"]

df["recommended_action"] = df.apply(
    lambda row: recommended_action(row["risk_tier"], row["primary_channel"], row["region_is_stretched"]),
    axis=1,
)

# ===========================================================================
# GLOSSARY
# ===========================================================================

with st.sidebar:
    st.header("Glossary")

    with st.expander("Digital Adoption Score", expanded=True):
        st.write(
            "A number from 0 (not digitally engaged at all) to 100 (fully digitally "
            "engaged) that summarises how comfortable and active a customer is with "
            "digital banking. Lower scores suggest a customer may struggle as banking "
            "moves online."
        )

    with st.expander("Risk Tier"):
        st.write(
            "A plain-language grouping of the Digital Adoption Score:\n\n"
            "- **High** -- score below 35. Likely to need support soon.\n"
            "- **Medium** -- score 35-55. Worth monitoring.\n"
            "- **Low** -- score 55 or above. Confidently digital."
        )


    with st.expander("Access Point"):
        st.write(
            "A physical place a customer can get in-person banking help: a branch or "
            "an ATM. We count these per region to see where in-person support is "
            "already stretched thin."
        )

    with st.expander("National Benchmark"):
        st.write(
            "The real, calculated national average of high-risk customers per branch/ATM "
            f"(currently **{national_ratio:.1f}**). A region is only flagged as 'stretched' "
            "if it sits above this actual number -- not an arbitrary top-3 or top-5 pick."
        )

    with st.expander("Priority Index"):
        st.write(
            "A single 0-1 score combining two things: how far below the risk threshold "
            "a customer's score is (**risk severity**), and how stretched their region's "
            "support capacity already is (**regional pressure**), weighted equally. "
            "Customers with a higher Priority Index should be contacted first when "
            "staff time is limited."
        )

    with st.expander("FTE (Full-Time Equivalent)"):
        st.write(
            "A standard way to measure staffing: one FTE = one person working full-time. "
            "We calculate how many FTEs are needed to contact every high-risk customer "
            "in a region within one quarter, at a chosen weekly contact rate."
        )

    st.markdown("---")

    st.caption(
        "**Data Source:**\n"
        "Synthetic consumer and infrastructure datasets\n"
        "(Central Bank of Ireland Student Data Challenge 2026)"
    )

    st.caption(
        "**Scope:**\n"
        "Irish individual consumers only"
    )

# ===========================================================================
# MAIN PAGE
# ===========================================================================
st.title("Digital Engagement Risk Dashboard")
st.caption(
    "Decision-support dashboard for identifying, understanding, and "
    "prioritising digitally at-risk customers"
)

tab1, tab2, tab3 = st.tabs([
    "Portfolio Overview",
    "Score a Customer",
    "Regional Priority Map",
])

# ---------------------------------------------------------------------------
# TAB 1 - DESCRIPTIVE: the portfolio-level picture
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("How digitally engaged is our customer base?")
    st.write(
        "This page answers one question: *is digital exclusion a real, sizeable "
        "problem in our customer base, and who does it affect most?*"
    )

    col1, col2, col3, col4 = st.columns(4)
    n_75plus = (df["age_band"] == "75_Plus").sum()
    col1.metric("Total customers", f"{len(df):,}")
    col2.metric(
        "Customers aged 75+",
        f"{n_75plus:,}",
    )
    col3.metric("Average engagement score", f"{df[TARGET].mean():.1f} / 100")
    col4.metric(
        "High-risk customers",
        f"{(df['risk_tier'] == 'High').sum():,}",
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.markdown("**Digital Adoption Score by Age Group**")

        age_order = ["18_24", "25_34", "35_44", "45_54", "55_64", "65_74", "75_Plus"]

        age_scores = df.groupby("age_band")[TARGET].mean().reindex(age_order)
        non_75_avg = age_scores.drop("75_Plus").mean()
        age_75_score = age_scores.loc["75_Plus"]

        st.caption(
            f"Customers under 75 average around {non_75_avg:.1f}, while 75+ customers average {age_75_score:.1f}"
        )

        fig, ax = plt.subplots(figsize=(6.5, 4))
        x_labels = [AGE_LABELS[a] for a in age_scores.index]
        colours = [COLOR_BASE] * 6 + [COLOR_RISK]

        bars = ax.bar(x_labels, age_scores.values, color=colours, edgecolor="white")

        ax.set_ylabel("Mean score")
        ax.set_xlabel("Age group")
        ax.set_ylim(0, 60)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLOR_NEUTRAL,
            )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DDDDDD")
        ax.spines["bottom"].set_color("#DDDDDD")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)

    with right:
        st.markdown("**Primary Banking Channel: Under 75 vs 75+**")
        st.caption("75+ customers rely far more heavily on Branch and ATM")
        df["is_75plus"] = df["age_band"] == "75_Plus"
        channel_compare = pd.crosstab(df["is_75plus"], df["primary_channel"], normalize="index")
        channel_compare.index = ["Under 75", "75_Plus"]

        # Remove Contactless from this Tab 1 comparison chart
        channel_compare = channel_compare.drop(columns=["Contactless"], errors="ignore")

        channel_compare = channel_compare.rename(columns=CHANNEL_LABELS)
        channel_compare.index = ["Under 75", "75+"]

        fig, ax = plt.subplots(figsize=(6, 4))
        channel_compare.T.plot(
            kind="bar",
            color=[COLOR_BASE, COLOR_RISK],
            edgecolor="white",
            ax=ax
        )

        ax.set_ylabel("Share of customers")
        ax.set_xlabel("Primary banking channel")

        # Remove unnecessary chart borders
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DDDDDD")
        ax.spines["bottom"].set_color("#DDDDDD")

        plt.xticks(rotation=30)

        ax.legend(
            ["Under 75", "75+"],
            frameon=False,
            fontsize=9,
            loc="upper left"
        )

        st.pyplot(fig)

    st.markdown("**Risk tier distribution across the full customer base**")
    st.caption(
        f"Most customers are classified as Medium risk, while {(df['risk_tier'] == 'High').mean() * 100:.1f}% fall into the High-risk tier."
    )
    tier_order = ["High", "Medium", "Low"]
    tier_counts = df["risk_tier"].value_counts().reindex(tier_order).fillna(0)

    tier_colours = {
        "High": COLOR_RISK,
        "Medium": COLOR_MED,
        "Low": COLOR_BASE,
    }

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.barh(
        tier_counts.index,
        tier_counts.values,
        color=[tier_colours[tier] for tier in tier_counts.index],
        edgecolor="white"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Number of customers")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDDDDD")
    ax.spines["bottom"].set_color("#DDDDDD")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 3000,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,}",
            va="center",
            ha="left",
            fontsize=9,
            color=COLOR_NEUTRAL,
        )

    st.pyplot(fig)

# ---------------------------------------------------------------------------
# TAB 2 - PREDICTIVE: interactive single-customer scorer
# ---------------------------------------------------------------------------

income_labels = {
    "Under_20K": "Under €20k",
    "20K_40K": "€20k–€40k",
    "40K_60K": "€40k–€60k",
    "60K_100K": "€60k–€100k",
    "Over_100K": "Over €100k",
}

instrument_labels = {
    "CARD_CONTACTLESS": "Contactless card",
    "CARD_VISA_DEBIT": "Visa debit card",
    "CARD_MASTERCARD_DEBIT": "Mastercard debit card",
    "CARD_VISA_CREDIT": "Visa credit card",
    "CARD_MASTERCARD_CREDIT": "Mastercard credit card",
    "SEPA_CT": "SEPA Credit Transfer",
    "SEPA_DD_CORE": "SEPA Direct Debit",
    "EMONEY_WALLET": "E-money wallet",
}

segment_labels = {
    "Established_Professional": "Established Professional",
    "Young_Digital_Native": "Young Digital Native",
    "Mature_Traditional": "Mature Traditional",
    "Senior": "Senior",
}

with tab2:
    st.subheader("Score an individual customer")

    st.write(
        "Enter a customer's profile to estimate their Digital Adoption Score, "
        "assign a risk tier, and receive a recommended intervention. "
        "You can also upload a CSV further down this page to score multiple customers."
    )

    st.caption(
        f"Predictions are generated using the trained regression model (R² = {model_r2:.2f} on unseen test data)."
    )

    with st.form("customer_scorer"):
        c1, c2 = st.columns(2)

        with c1:
            age_band = st.selectbox(
                "Age group",
                ["18_24", "25_34", "35_44", "45_54", "55_64", "65_74", "75_Plus"],
                index=6,
                format_func=lambda x: AGE_LABELS.get(x, x),
                help="The customer's age group",
            )
            segment = st.selectbox(
                "Customer segment",
                sorted(df["segment"].dropna().unique()),
                format_func=lambda x: segment_labels.get(x, x.replace("_", " ")),
                help="The PSP's internal customer classification",
            )
            income_band = st.selectbox(
                "Income band",
                [
                    "Under_20K",
                    "20K_40K",
                    "40K_60K",
                    "60K_100K",
                    "Over_100K",
                ],
                format_func=lambda x: income_labels.get(x, x),
                help="The customer's declared income bracket",
            )
            region = st.selectbox(
                "Region",
                sorted(df["region"].dropna().unique()),
                format_func=lambda x: REGION_LABELS.get(x, x),
                help="The customer's region of residence.",
            )

        with c2:
            tenure = st.slider(
                "Account tenure (months)", min_value=0, max_value=240, value=36,
                help="How long the customer has held their account",
            )
            primary_channel = st.selectbox(
                "Primary banking channel",
                sorted(df["primary_channel"].dropna().unique()),
                format_func=lambda x: CHANNEL_LABELS.get(x, x.replace("_", " ")),
                help="The channel the customer uses most often",
            )
            primary_instrument = st.selectbox(
                "Primary payment instrument",
                sorted(df["primary_instrument"].dropna().unique()),
                format_func=lambda x: instrument_labels.get(x, x.replace("_", " ").title()),
                help="The payment method the customer uses most often",
            )

        submitted = st.form_submit_button("Score this customer", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "age_band": age_band, "segment": segment, "income_band": income_band,
            "region": region, "account_tenure_months": tenure,
            "primary_channel": primary_channel, "primary_instrument": primary_instrument,
        }])
        predicted_score = pipeline.predict(customer)[0]
        tier = assign_risk_tier(predicted_score)
        stretched = region in stretched_regions
        action = recommended_action(tier, primary_channel, stretched)

        tier_colour = {"High": COLOR_RISK, "Medium": COLOR_MED, "Low": COLOR_BASE}[tier]

        st.markdown("### Result")
        r1, r2c, r3 = st.columns(3)
        r1.metric("Digital Adoption Score", f"{predicted_score:.1f} / 100")
        r2c.markdown(
            f"""
            <div style="padding-top: 20px;">
                <div style="font-size: 0.95rem; font-weight: 600; margin-bottom: 8px;">
                    Risk tier
                </div>
                <span style="
                    color:{tier_colour};
                    font-weight:700;
                    font-size:1.3em;
                    border:1px solid {tier_colour};
                    border-radius:6px;
                    padding:2px 10px;
                ">
                    {tier}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        r3.metric("Region outreach capacity", "Stretched" if stretched else "Comfortable")

        st.info(f"**Recommended action:** {action}")

    st.markdown("---")

    # -----------------------------------------------------------------
    # BULK SCORING
    # -----------------------------------------------------------------
    st.markdown("### Bulk customer scoring")
    st.write(
        "Upload a CSV to score multiple customers using the same trained model and decision rules."
    )

    template = pd.DataFrame([{
        "customer_reference": "EXAMPLE-001",
        "age_band": "75_Plus", "segment": "Senior", "income_band": "20K_40K",
        "region": "Dublin", "account_tenure_months": 48,
        "primary_channel": "Branch", "primary_instrument": "CARD_VISA_DEBIT",
    }])
    st.download_button(
        "Download template CSV",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="customer_scoring_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload your customer CSV", type=["csv"])

    if uploaded_file is not None:
        bulk_df = pd.read_csv(uploaded_file)
        bulk_df = bulk_df.dropna(how="all")
        missing_cols = [c for c in FEATURES if c not in bulk_df.columns]

        if missing_cols:
            st.error(
                f"This file is missing the following required column(s): {', '.join(missing_cols)}. "
                "Download the template above to see the exact format expected."
            )
        elif len(bulk_df) == 0:
            st.error("No customer rows were found in this file.")
        else:
            corrections = []
            for col in CATEGORICAL_COLS:
                known_values = df[col].dropna().unique()
                lookup = {str(v).strip().lower(): v for v in known_values}

                def fix_value(val, col=col, lookup=lookup):
                    if pd.isna(val):
                        return val

                    raw_value = str(val).strip()
                    key = raw_value.lower()
                    key_underscore = raw_value.replace(" ", "_").lower()

                    if key in lookup:
                        if lookup[key] != val:
                            corrections.append((col, str(val), lookup[key]))
                        return lookup[key]

                    if key_underscore in lookup:
                        if lookup[key_underscore] != val:
                            corrections.append((col, str(val), lookup[key_underscore]))
                        return lookup[key_underscore]

                    corrections.append((col, str(val), None))
                    return val

                bulk_df[col] = bulk_df[col].apply(fix_value)

            bulk_df["account_tenure_months"] = pd.to_numeric(
                bulk_df["account_tenure_months"], errors="coerce"
            )

            recognised_corrections = [c for c in corrections if c[2] is not None]
            unrecognised_values = [c for c in corrections if c[2] is None]

            if recognised_corrections:
                examples = "; ".join(
                    f"'{val}' in {col} read as '{fixed}'"
                    for col, val, fixed in list(dict.fromkeys(recognised_corrections))[:6]
                )
                st.warning(
                    f"{len(set(recognised_corrections))} value(s) did not exactly match our "
                    f"known categories, usually just a difference in capital letters or spacing, "
                    f"and were automatically corrected before scoring. For example: {examples}."
                )

            incomplete_mask = bulk_df[FEATURES].isna().any(axis=1)
            incomplete_count = int(incomplete_mask.sum())
            scoreable_df = bulk_df[~incomplete_mask].copy()

            if unrecognised_values:
                st.warning(
                    f"{len(unrecognised_values)} row(s) contained values we could not recognise "
                    "and were excluded from scoring. Please check the template and try again."
                )

            if incomplete_count > 0:
                st.warning(
                    f"{incomplete_count} row(s) have missing values and were excluded from scoring. "
                    "Every required field must be completed before a customer can be scored."
                )

            if len(scoreable_df) == 0:
                st.error("No complete customer rows were left to score after checking the file.")
            else:
                scoreable_df["predicted_score"] = pipeline.predict(scoreable_df[FEATURES])
                scoreable_df["risk_tier"] = scoreable_df["predicted_score"].apply(assign_risk_tier)
                scoreable_df["region_is_stretched"] = scoreable_df["region"].isin(stretched_regions)
                scoreable_df["recommended_action"] = scoreable_df.apply(
                    lambda row: recommended_action(row["risk_tier"], row["primary_channel"],
                                                   row["region_is_stretched"]),
                    axis=1,
                )

                st.success(f"Scored {len(scoreable_df):,} customers.")

                b1, b2, b3 = st.columns(3)
                bulk_tier_counts = scoreable_df["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
                b1.metric("High risk", f"{int(bulk_tier_counts['High']):,}")
                b2.metric("Medium risk", f"{int(bulk_tier_counts['Medium']):,}")
                b3.metric("Low risk", f"{int(bulk_tier_counts['Low']):,}")

                display_cols = [c for c in ["customer_reference"] if c in scoreable_df.columns] + [
                    "age_band", "region", "primary_channel", "predicted_score", "risk_tier", "recommended_action"
                ]
                st.dataframe(
                    scoreable_df[display_cols].sort_values("predicted_score").rename(columns={
                        "customer_reference": "Customer reference", "age_band": "Age band",
                        "region": "Region", "primary_channel": "Primary channel",
                        "predicted_score": "Predicted score", "risk_tier": "Risk tier",
                        "recommended_action": "Recommended action",
                    }),
                    use_container_width=True, hide_index=True,
                    column_config={
                        "Recommended action": st.column_config.TextColumn(width="large"),
                    },
                )

                st.download_button(
                    "Download full scored results as CSV",
                    data=scoreable_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_customers.csv",
                    mime="text/csv",
                )

# ---------------------------------------------------------------------------
# TAB 3 - PRESCRIPTIVE: the action plan
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Where and how should we act?")
    st.caption(
        "Turn model predictions into practical actions: who to contact, where to focus, and how many staff may be required."
    )

    # --- Section 1: contact method ---
    st.markdown("#### Who to contact, and how")

    st.markdown("**Primary banking channel by risk tier**")
    st.caption(
        "High-risk customers rely more on Branch and ATM, while low-risk customers are predominantly digital users."
    )

    high_mix = df[df["risk_tier"] == "High"]["primary_channel"].value_counts(normalize=True)
    low_mix = df[df["risk_tier"] == "Low"]["primary_channel"].value_counts(normalize=True)

    channel_order = ["ATM", "Branch", "Mobile_App", "POS_Terminal", "Web_Portal"]

    channel_evidence = pd.DataFrame({
        "High risk": high_mix.reindex(channel_order).fillna(0),
        "Low risk": low_mix.reindex(channel_order).fillna(0),
    })

    channel_evidence.index = [CHANNEL_LABELS[channel] for channel in channel_evidence.index]

    fig, ax = plt.subplots(figsize=(8, 3.5))

    channel_evidence.plot(
        kind="bar",
        color=[COLOR_RISK, COLOR_BASE],
        edgecolor="white",
        ax=ax,
    )

    ax.set_ylabel("Share of customers")
    ax.set_xlabel("Primary banking channel")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDDDDD")
    ax.spines["bottom"].set_color("#DDDDDD")

    plt.xticks(rotation=25)

    ax.legend(
        ["High risk", "Low risk"],
        frameon=False,
        fontsize=9,
        loc="upper right",
    )

    st.pyplot(fig)
    with st.expander("Why we personalise the contact method"):
        st.markdown("""
    Customers prefer different banking channels, so **outreach should be tailored to the channel they already use.**

    Recommended approach by primary banking channel:

    - **Branch users:** Offer support during their next branch visit.
    - **ATM users:** Arrange an outbound phone call, as they have limited interaction with staff.
    - **POS Terminal users:** Use postal or telephone outreach, as these customers interact mainly through merchants rather than directly with the PSP.
    - **Mobile App and Web Portal users:** Deliver in-app prompts or other digital messages, as these customers are already comfortable using digital channels.
    """)
    st.markdown("---")

    # --- Section 2: where to focus ---
    st.markdown("#### Where to focus first")

    st.markdown("**Regional support pressure by region**")
    st.caption(
        "Regions above the national benchmark have more high-risk customers relative to available branch/ATM capacity."
    )

    plot_priority = priority.copy()
    plot_priority["region_display"] = plot_priority["region"].map(lambda x: REGION_LABELS.get(x, x))

    bar_colours = [
        COLOR_RISK if r else COLOR_BASE
        for r in plot_priority["above_national_average"]
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        plot_priority["region_display"][::-1],
        plot_priority["high_risk_per_access_point"][::-1],
        color=bar_colours[::-1],
        edgecolor="white",
    )

    ax.axvline(
        national_ratio,
        color="#666666",
        linestyle="--",
        linewidth=1.5,
    )

    ax.text(
        national_ratio + 0.15,
        len(plot_priority) - 0.4,
        f"National average ({national_ratio:.1f})",
        fontsize=9,
        color="#666666",
    )

    ax.set_xlabel("High-risk customers per access point")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDDDDD")
    ax.spines["bottom"].set_color("#DDDDDD")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            va="center",
            ha="left",
            fontsize=9,
            color=COLOR_NEUTRAL,
        )

    st.pyplot(fig)

    st.dataframe(
        priority[["region", "n_high_risk", "access_points", "high_risk_per_access_point",
                  "above_national_average"]]
        .assign(region=lambda d: d["region"].map(lambda x: REGION_LABELS.get(x, x)))
        .rename(columns={
            "region": "Region",
            "n_high_risk": "High-risk customers",
            "access_points": "Branches/ATMs",
            "high_risk_per_access_point": "High-risk per branch/ATM",
            "above_national_average": "Escalated?",
        }),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Why this cut-off, and not an arbitrary one"):
        st.write(
            f"A region is only escalated if it exceeds the calculated national average of "
            f"**{national_ratio:.2f} high-risk customers per branch or ATM**. In the current "
            f"dataset, **{len(stretched_regions)} of {len(priority)} regions** exceed this "
            f"benchmark. This threshold is based on a measurable national benchmark that anyone "
            f"can verify, rather than an arbitrary choice such as selecting 'the three worst regions'."
        )

    st.markdown("---")

    # --- Section 3: priority queue ---
    st.markdown("#### Who's first in line")
    high_only = df[df["risk_severity"] > 0].sort_values("priority_index", ascending=False)
    max_rows = min(len(high_only), 100)

    n_show = st.slider(
        "How many customers to show in the priority queue preview?",
        min_value=5,
        max_value=max_rows,
        value=min(10, max_rows),
    )
    queue_display = high_only.head(n_show)[[
        "profile_id", "region", "predicted_score", "priority_index",
        "primary_channel", "recommended_action"
    ]].copy()
    download_queue = high_only[[
        "profile_id",
        "region",
        "predicted_score",
        "priority_index",
        "primary_channel",
        "recommended_action",
    ]].rename(columns={
        "profile_id": "Customer ID",
        "region": "Region",
        "predicted_score": "Predicted score",
        "priority_index": "Priority index",
        "primary_channel": "Primary channel",
        "recommended_action": "Recommended action",
    })

    queue_display["primary_channel"] = queue_display["primary_channel"].map(
        lambda x: CHANNEL_LABELS.get(x, x)
    )

    queue_display = queue_display.rename(columns={
        "profile_id": "Customer ID", "region": "Region", "predicted_score": "Predicted score",
        "priority_index": "Priority index", "primary_channel": "Primary channel",
        "recommended_action": "Recommended action",
    })
    st.dataframe(
        queue_display,
        width=1500,
        height=420,
        hide_index=True,
        column_config={
            "Recommended action": st.column_config.TextColumn(
                width="large"
            )
        }
    )

    st.download_button(
        "Download full priority queue (CSV)",
        data=download_queue.to_csv(index=False).encode("utf-8"),
        file_name="digital_engagement_priority_queue.csv",
        mime="text/csv",
    )
    with st.expander("Why a ranked queue instead of a shortlist"):
        top10_share = (
            high_only.head(int(len(high_only) * 0.10))["risk_severity"].sum()
            / high_only["risk_severity"].sum()
        )

        st.write(
            f"The top 10% most-severe customers account for only {top10_share * 100:.0f}% "
            "of the total risk severity, indicating that risk is spread broadly across the "
            "customer base rather than concentrated in a handful of extreme cases. "
            "For this reason, every customer is ranked in a single priority queue rather "
            "than focusing only on the highest-risk few."
        )
    st.markdown("---")

    # --- Section 4: staffing calculator ---
    st.markdown("#### How many staff you need")
    st.caption("Adjust these to match your own team's real numbers.")
    capacity_per_week = st.slider("Assumed contacts per staff member per week", 5, 30, 15)
    target_weeks = st.slider("Target weeks to clear the backlog (13 = one quarter)", 4, 26, 13)

    priority["FTEs_needed"] = np.ceil(
        priority["n_high_risk"] / (capacity_per_week * target_weeks)
    )

    plot_staffing = priority.copy()
    plot_staffing["region_display"] = plot_staffing["region"].map(
        lambda x: REGION_LABELS.get(x, x)
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    bars = ax.barh(
        plot_staffing["region_display"][::-1],
        plot_staffing["FTEs_needed"][::-1],
        color=COLOR_BASE,
        edgecolor="white",
    )

    ax.set_xlabel("Full-time staff (FTEs) needed")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDDDDD")
    ax.spines["bottom"].set_color("#DDDDDD")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width)}",
            va="center",
            ha="left",
            fontsize=9,
            color=COLOR_NEUTRAL,
        )

    st.pyplot(fig)

    total_fte = priority["FTEs_needed"].sum()
    m1, m2 = st.columns(2)
    m1.metric(
        f"Total FTEs needed nationally in {target_weeks} weeks",
        f"{total_fte:.0f}",
    )
    priority_customers = df[(df["risk_tier"] == "High") & (df["region_is_stretched"])]
    m2.metric(
        "Priority customers (High risk + in an escalated region)",
        f"{len(priority_customers):,}",
        help="High-risk customers located in a region above the national capacity benchmark.",
    )
    with st.expander("Why these numbers aren't guesses"):
        st.write(
            "Customer counts per region are real, computed data. How many customers one "
            "staff member can realistically contact per week is not something the dataset "
            "can tell — that depends on your own team. That is why it is an adjustable "
            "slider rather than a fixed number. Move both sliders to match your PSP's "
            "capacity and deadline, and the staffing estimate recalculates immediately."
        )
