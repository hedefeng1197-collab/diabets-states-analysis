"""Diabetes Statistics Lab (Slide-Aligned v2.1 GUI).

Run with:  streamlit run app.py
Put the Kaggle CDC BRFSS 2015 CSV in dataset/ (or upload it in the sidebar).
Statistical associations do not prove causation and are not medical advice.
"""
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Diabetes Statistics Lab (Slide-Aligned)", layout="wide")
sns.set_theme(style="whitegrid")

AGE_MID = {
    1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52,
    8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 82,
}
OPS = {
    "==": lambda s, v: s == v,
    ">=": lambda s, v: s >= v,
    "<=": lambda s, v: s <= v,
    ">": lambda s, v: s > v,
    "<": lambda s, v: s < v,
    "!=": lambda s, v: s != v,
}

SLIDE_BENCHMARKS = [
    ("One-Sample T-Test", "BMI vs. 25.0", "t = 257.8", "< 0.0001", "Reject H0: Mean BMI exceeds healthy threshold"),
    ("Independent T-Test", "BMI: Diabetic vs. Non-Diabetic", "t = 99.6", "< 0.0001", "Reject H0: Diabetic BMI significantly higher"),
    ("Chi-Square Test", "PhysActivity x Diabetes", "chi2 = 3539.4", "< 0.0001", "Reject H0: Activity & diabetes dependent"),
    ("One-Way ANOVA", "BMI across 5 GenHlth Tiers", "F = 4412.8", "< 0.0001", "Reject H0: Mean BMI differs across health tiers"),
]


@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    if "Diabetes_binary" not in df.columns and "Diabetes_012" in df.columns:
        df["Diabetes_binary"] = (df["Diabetes_012"] == 2).astype(int)
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)
    if "Age" in df.columns:
        df["AgeYears"] = df["Age"].map(AGE_MID)
    df["Group"] = df["Diabetes_binary"].map({0: "Non-Diabetic", 1: "Diabetic"})
    if "BMI" in df.columns:
        df["Obese"] = (df["BMI"] >= 30).astype(int)
    return df


def iqr_mask(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def decide(p, alpha):
    return "Reject H0" if p < alpha else "Fail to reject H0"


def lifestyle_rates(df):
    rows = []
    if "PhysActivity" in df.columns:
        inactive = df.loc[df["PhysActivity"] == 0, "Diabetes_binary"].mean() * 100
        active = df.loc[df["PhysActivity"] == 1, "Diabetes_binary"].mean() * 100
        rows.extend([
            ("Physically Inactive", inactive, "#D92B4B"),
            ("Physically Active", active, "#0F8A78"),
        ])
    if "Smoker" in df.columns:
        smoker = df.loc[df["Smoker"] == 1, "Diabetes_binary"].mean() * 100
        non_smoker = df.loc[df["Smoker"] == 0, "Diabetes_binary"].mean() * 100
        rows.extend([
            ("Smoker (100+ Cigarettes)", smoker, "#D92B4B"),
            ("Non-Smoker", non_smoker, "#0F8A78"),
        ])
    return pd.DataFrame(rows, columns=["Category", "Prevalence", "Color"])


# ----------------------------------------------------------------------------- sidebar
st.title("Diabetes Statistics Lab")
st.caption(
    "Slide-aligned PyCharm + Streamlit GUI for the CDC BRFSS 2015 analysis. "
    "Associations do not prove causation and are not medical advice."
)

files = sorted(glob.glob("dataset/*.csv"))
source = st.sidebar.selectbox("Data file", files) if files else st.sidebar.file_uploader("Upload Kaggle CSV", type="csv")
if source is None:
    st.info("Put the Kaggle CSV in dataset/ or upload it in the sidebar to start.")
    st.stop()

df = load_data(source)
numeric_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if df[c].nunique() <= 15 and c != "Group"]

st.sidebar.metric("Rows (N)", f"{len(df):,}")
st.sidebar.metric("Columns", df.shape[1])
st.sidebar.metric("Diabetes Prevalence P(D)", f"{df['Diabetes_binary'].mean():.2%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 Cohort & Descriptive",
    "2 Visuals & Correlations",
    "3 Probability & Models",
    "4 Hypothesis Lab",
    "5 Findings, Repo & Conclusion",
])

# ----------------------------------------------------------------------------- tab 1 (Slides 3-6)
with tab1:
    st.subheader("Cohort Audit & Descriptive Statistics (Slides 3–6)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{len(df):,}")
    c2.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    c3.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
    if "BMI" in df.columns:
        bmi_out = iqr_mask(df["BMI"])
        c4.metric("BMI IQR Outliers", f"{int(bmi_out.sum()):,}")

    chosen = st.multiselect(
        "Summary variables",
        numeric_cols,
        default=[c for c in ["BMI", "Age", "GenHlth", "PhysHlth", "MentHlth", "Diabetes_binary"] if c in numeric_cols],
    )
    if chosen:
        desc = df[chosen].describe().T
        desc["median"] = df[chosen].median()
        desc["IQR"] = df[chosen].quantile(0.75) - df[chosen].quantile(0.25)
        st.dataframe(desc)

    if "BMI" in df.columns:
        st.subheader("BMI Distribution & Group Shift (Slide 6)")
        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.histplot(df["BMI"], bins=40, color="#0F8A78", ax=ax)
            ax.axvline(41.5, color="#D92B4B", linestyle="--", label="1.5x IQR threshold (~41.5)")
            ax.set_xlabel("BMI (kg/m²)")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.boxplot(data=df, x="Group", y="BMI", showfliers=False, ax=ax)
            means = df.groupby("Group")["BMI"].mean()
            st.pyplot(fig) if False else None
            ax.set_title(
                f"Mean BMI: Non-Diabetic {means.get('Non-Diabetic', np.nan):.2f} vs "
                f"Diabetic {means.get('Diabetic', np.nan):.2f}"
            )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ----------------------------------------------------------------------------- tab 2 (Slides 11-12)
with tab2:
    st.subheader("Lifestyle Bar Chart & Age-BMI Mean Trend (Slide 11)")
    col_l, col_r = st.columns(2)
    with col_l:
        rates_df = lifestyle_rates(df)
        if not rates_df.empty:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.barh(rates_df["Category"][::-1], rates_df["Prevalence"][::-1], color=rates_df["Color"][::-1])
            ax.set_xlabel("Diabetes Prevalence (%)")
            ax.set_title("Diabetes Rate by Lifestyle")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("PhysActivity / Smoker columns not found in this CSV.")

    with col_r:
        if "Age" in df.columns and "BMI" in df.columns:
            trend = df.groupby(["Age", "Group"])["BMI"].mean().unstack()
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for grp, color in [("Diabetic", "#D92B4B"), ("Non-Diabetic", "#0F8A78")]:
                if grp in trend.columns:
                    ax.plot(trend.index, trend[grp], marker="o", linestyle="--", color=color, label=grp)
            ax.set_xlabel("Age Tier (1–13)")
            ax.set_ylabel("Mean BMI (kg/m²)")
            ax.set_title("Age Tier vs. Mean BMI")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Pearson (r) & Spearman (rho) Correlation Matrix (Slide 12)")
    corr_cols = st.multiselect(
        "Correlation variables",
        numeric_cols,
        default=[c for c in ["Diabetes_binary", "GenHlth", "HighBP", "BMI", "Age", "PhysActivity"] if c in numeric_cols],
    )
    if len(corr_cols) >= 2:
        pearson_df = df[corr_cols].corr(method="pearson")
        spearman_df = df[corr_cols].corr(method="spearman")

        c_left, c_right = st.columns(2)
        with c_left:
            fig, ax = plt.subplots(figsize=(6.2, 4.6))
            sns.heatmap(pearson_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
            ax.set_title("Pearson r Heatmap")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c_right:
            st.markdown("**Spearman Rank Correlation (rho)**")
            st.dataframe(spearman_df.round(3))

# ----------------------------------------------------------------------------- tab 3 (Slides 7-8)
with tab3:
    st.subheader("Probability & Theoretical Models (Slides 7–8)")
    p_d = df["Diabetes_binary"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P(D)", f"{p_d:.2%}")
    c2.metric("P(D')", f"{1 - p_d:.2%}")
    if "Obese" in df.columns:
        joint = ((df["Diabetes_binary"] == 1) & (df["Obese"] == 1)).mean()
        cond = df.loc[df["Obese"] == 1, "Diabetes_binary"].mean()
        c3.metric("Joint P(D n O)", f"{joint:.2%}")
        c4.metric("Conditional P(D | O)", f"{cond:.2%}")

    n_bin = st.number_input("Binomial trials (n)", min_value=1, value=20, step=1)
    k_bin = st.number_input("Minimum cases (k for P(X >= k))", min_value=0, value=3, step=1)
    dist = stats.binom(int(n_bin), float(p_d))
    st.write(
        f"E[X] = {n_bin * p_d:.2f} | Var(X) = {n_bin * p_d * (1 - p_d):.2f} | "
        f"P(X >= {int(k_bin)}) = {dist.sf(int(k_bin) - 1):.1%}"
    )

# ----------------------------------------------------------------------------- tab 4 (Slides 9-10)
with tab4:
    st.subheader("Full-Cohort Slide Benchmarks & Interactive Lab (Slides 9–10)")
    bench_df = pd.DataFrame(SLIDE_BENCHMARKS, columns=["Test", "Variables", "Statistic", "P-Value", "Slide Interpretation"])
    st.dataframe(bench_df, use_container_width=True)

    st.markdown("### Run on Loaded Dataset")
    use_all = st.checkbox("Use full dataset (slower on huge CSVs)", value=len(df) <= 50000)
    sample_n = st.slider("Sample size (when not using full)", 1000, min(50000, len(df)), min(10000, len(df)), step=1000)
    work = df if use_all else df.sample(sample_n, random_state=42)

    test_kind = st.selectbox("Test", ["One-sample t-test (BMI vs 25)", "Independent t-test (BMI by Diabetes)", "Chi-square (PhysActivity x Diabetes)"])
    alpha = st.selectbox("alpha", [0.05, 0.01, 0.10])
    if st.button("Execute Test"):
        if test_kind.startswith("One-sample") and "BMI" in work.columns:
            stat_val, p_val = stats.ttest_1samp(work["BMI"].dropna(), 25.0)
            st.write(f"t = {stat_val:.3f}, p = {p_val:.4g} -> **{decide(p_val, alpha)}**")
        elif test_kind.startswith("Independent") and "BMI" in work.columns:
            a = work.loc[work["Diabetes_binary"] == 1, "BMI"].dropna()
            b = work.loc[work["Diabetes_binary"] == 0, "BMI"].dropna()
            stat_val, p_val = stats.ttest_ind(a, b, equal_var=False)
            st.write(f"t = {stat_val:.3f}, p = {p_val:.4g} -> **{decide(p_val, alpha)}**")
        elif test_kind.startswith("Chi-square") and "PhysActivity" in work.columns:
            tab = pd.crosstab(work["PhysActivity"], work["Diabetes_binary"])
            stat_val, p_val, _, _ = stats.chi2_contingency(tab)
            st.write(f"chi2 = {stat_val:.3f}, p = {p_val:.4g} -> **{decide(p_val, alpha)}**")

# ----------------------------------------------------------------------------- tab 5 (Slides 13-15)
with tab5:
    st.subheader("Final Analysis, Limitations, Workflow & Conclusion (Slides 13–15)")
    if "Obese" in df.columns:
        obese_risk = df.loc[df["Obese"] == 1, "Diabetes_binary"].mean() * 100
        non_obese_risk = df.loc[df["Obese"] == 0, "Diabetes_binary"].mean() * 100
        st.write(f"**Obesity Multiplier (current data):** {obese_risk:.2f}% vs. {non_obese_risk:.2f}% non-obese.")

    st.markdown(
        """
        - **Study Limitations:** Self-reported BRFSS phone survey bias, cross-sectional snapshot (no longitudinal tracking), and non-causation.
        - **GitHub & PyCharm Workflow:** `README.md`, `requirements.txt`, `analysis.ipynb`, `app.py`, `report.pdf` (`feature/eda-descriptive`, `v1.0-notebook`, `v2.0-gui`).
        - **Conclusion:** BMI, physical activity, and general health are strong statistical indicators for prevention—not medical diagnoses.
        """
    )
