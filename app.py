"""Diabetes Statistics Lab (v2.0 GUI).

Run with:  streamlit run app.py
Put the Kaggle CSV in the dataset/ folder (or upload it in the sidebar).
Statistical associations do not prove causation and are not medical advice.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Diabetes Statistics Lab", layout="wide")
sns.set_theme(style="whitegrid")

AGE_MID = {1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 82}
OPS = {"==": lambda s, v: s == v, ">=": lambda s, v: s >= v, "<=": lambda s, v: s <= v,
       ">": lambda s, v: s > v, "<": lambda s, v: s < v, "!=": lambda s, v: s != v}


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    if "Diabetes_binary" not in df.columns and "Diabetes_012" in df.columns:
        df["Diabetes_binary"] = (df["Diabetes_012"] == 2).astype(int)
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)
    if "Age" in df.columns:
        df["AgeYears"] = df["Age"].map(AGE_MID)
    df["Group"] = df["Diabetes_binary"].map({0: "Non-diabetic", 1: "Diabetic"})
    df["Obese"] = (df["BMI"] >= 30).astype(int)
    return df


def iqr_mask(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def event_mask(df, var, op, value):
    return OPS[op](df[var], value)


def decide(p, alpha):
    return "Reject H0" if p < alpha else "Fail to reject H0"


# ----------------------------------------------------------------------------- sidebar
st.title("Diabetes Statistics Lab")
st.caption("Probability and Statistics project, v2.0 interactive GUI. "
           "Associations do not prove causation and are not medical advice.")

BASE = Path(__file__).resolve().parent          # the folder that contains app.py
files = sorted(str(p) for p in (BASE / "dataset").glob("*.csv"))
source = None
if files:
    source = st.sidebar.selectbox("Data file", files)
else:
    source = st.sidebar.file_uploader("Upload the Kaggle CSV", type="csv")
if source is None:
    st.info(f"No CSV found in {BASE / 'dataset'}. Put the Kaggle CSV there, or upload it in the sidebar.")
    st.stop()
    # only reached when the file is started with "python app.py" instead of "streamlit run app.py"
    raise SystemExit("Start the app with:  streamlit run app.py   (and put the Kaggle CSV in the dataset/ folder)")

df = load_data(source)
numeric_cols = [c for c in df.select_dtypes(include="number").columns]
cat_cols = [c for c in df.columns if df[c].nunique() <= 15 and c != "Group"]
st.sidebar.metric("Rows", f"{len(df):,}")
st.sidebar.metric("Columns", df.shape[1])
st.sidebar.metric("Diabetic share", f"{df['Diabetes_binary'].mean():.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["1 Data Explorer", "2 Descriptive & Visuals",
                                  "3 Probability Calculator", "4 Hypothesis Testing Lab"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Dataset preview")
    n_rows = st.slider("Rows to show", 5, 100, 10)
    st.dataframe(df.head(n_rows))

    st.subheader("Summary table")
    chosen = st.multiselect("Variables", list(df.columns), default=numeric_cols[:6])
    chosen = chosen or numeric_cols[:6]
    st.dataframe(df[chosen].describe().T)

    st.subheader("Missing values and duplicates")
    miss = df.isna().sum().rename("missing values").to_frame()
    st.dataframe(miss[miss["missing values"] > 0] if miss["missing values"].sum() else miss.head(5))
    st.write(f"Total missing: **{int(df.isna().sum().sum())}**   |   Duplicate rows: **{int(df.duplicated().sum()):,}**")

    st.subheader("Outlier and range filter")
    var = st.selectbox("Variable to filter", numeric_cols, index=numeric_cols.index("BMI") if "BMI" in numeric_cols else 0)
    lo, hi = float(df[var].min()), float(df[var].max())
    rng = st.slider("Keep values between", lo, hi, (lo, hi))
    drop_out = st.checkbox("Remove IQR outliers", value=False)
    filt = df[(df[var] >= rng[0]) & (df[var] <= rng[1])]
    flagged = iqr_mask(filt[var])
    if drop_out:
        filt = filt[~flagged]
    st.write(f"Outliers by the IQR rule: **{int(flagged.sum()):,}** ({flagged.mean():.2%}). Rows kept: **{len(filt):,}** of {len(df):,}.")
    st.dataframe(filt.groupby("Group")[var].describe())

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Chart builder")
    kind = st.selectbox("Chart type", ["Histogram", "Box plot", "Bar chart", "Scatter plot", "Correlation heatmap"])
    by_group = st.checkbox("Split by diabetes status", value=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    note = ""
    if kind == "Histogram":
        v = st.selectbox("Numeric variable", numeric_cols, index=numeric_cols.index("BMI") if "BMI" in numeric_cols else 0, key="h")
        bins = st.slider("Bins", 10, 100, 40)
        sns.histplot(data=df, x=v, hue="Group" if by_group else None, bins=bins, stat="density",
                     common_norm=False, element="step", ax=ax)
        note = f"Mean of {v}: {df[v].mean():.2f}, median {df[v].median():.2f}, skewness {df[v].skew():.2f}."
    elif kind == "Box plot":
        v = st.selectbox("Numeric variable", numeric_cols, index=numeric_cols.index("BMI") if "BMI" in numeric_cols else 0, key="b")
        sns.boxplot(data=df, x="Group" if by_group else None, y=v, ax=ax, flierprops={"markersize": 2})
        note = "The box is Q1-Q3, the line is the median, dots beyond the whiskers are outliers (IQR rule)."
    elif kind == "Bar chart":
        v = st.selectbox("Categorical variable", cat_cols, key="bar")
        prev = df.groupby(v)["Diabetes_binary"].mean() * 100
        sns.barplot(x=prev.index.astype(str), y=prev.values, color="#2F6FED", ax=ax)
        ax.set_ylabel("Diabetes prevalence (%)")
        note = f"Highest prevalence: {prev.idxmax()} ({prev.max():.1f}%); lowest: {prev.idxmin()} ({prev.min():.1f}%)."
    elif kind == "Scatter plot":
        x = st.selectbox("X variable", numeric_cols, index=numeric_cols.index("AgeYears") if "AgeYears" in numeric_cols else 0, key="sx")
        y = st.selectbox("Y variable", numeric_cols, index=numeric_cols.index("BMI") if "BMI" in numeric_cols else 0, key="sy")
        n = st.slider("Random points", 200, 5000, 2000)
        sub = df.sample(min(n, len(df)), random_state=42)
        sns.scatterplot(data=sub, x=x, y=y, hue="Group" if by_group else None, alpha=0.4, s=18, ax=ax)
        note = f"Pearson r = {df[x].corr(df[y]):.3f} for the whole data set."
    else:
        cols = st.multiselect("Variables", numeric_cols, default=[c for c in ["Diabetes_binary", "BMI", "AgeYears", "GenHlth", "PhysHlth", "HighBP", "PhysActivity"] if c in numeric_cols])
        cols = cols or numeric_cols[:6]
        sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        note = "Values near +1 or -1 are strong linear relations; near 0 is no linear relation."
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("**Interpretation:** " + note)

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Probability calculator")
    mode = st.radio("Type", ["Basic and complement", "Joint", "Conditional", "Binomial", "Normal"], horizontal=True)

    def event_inputs(prefix, default_var):
        c1, c2, c3 = st.columns(3)
        with c1:
            var = st.selectbox(f"Event {prefix}: variable", numeric_cols, index=numeric_cols.index(default_var) if default_var in numeric_cols else 0, key=f"v{prefix}")
        with c2:
            op = st.selectbox("operator", list(OPS), key=f"o{prefix}")
        with c3:
            val = st.number_input("value", value=1.0 if df[var].nunique() <= 2 else float(df[var].median()), key=f"x{prefix}")
        return event_mask(df, var, op, val), f"{var} {op} {val:g}"

    if mode == "Basic and complement":
        a, la = event_inputs("A", "Diabetes_binary")
        st.metric(f"P({la})", f"{a.mean():.4f}")
        st.metric("Complement  1 - P(A)", f"{1 - a.mean():.4f}")
        st.write(f"{int(a.sum()):,} of {len(df):,} respondents satisfy the event.")
    elif mode == "Joint":
        a, la = event_inputs("A", "Diabetes_binary")
        b, lb = event_inputs("B", "Obese")
        st.metric(f"P(A and B)", f"{(a & b).mean():.4f}")
        st.metric("P(A or B) = P(A) + P(B) - P(A and B)", f"{(a | b).mean():.4f}")
        st.write(f"A: {la}   |   B: {lb}   |   independent if P(A) x P(B) = P(A and B): "
                 f"{a.mean() * b.mean():.4f} vs {(a & b).mean():.4f}")
    elif mode == "Conditional":
        a, la = event_inputs("A", "Diabetes_binary")
        b, lb = event_inputs("B", "Obese")
        if b.sum() == 0:
            st.warning("Event B never happens, so P(A | B) is undefined.")
        else:
            st.metric("P(A | B) = P(A and B) / P(B)", f"{(a & b).mean() / b.mean():.4f}")
            st.write(f"A: {la}   |   B: {lb}   |   P(A) alone = {a.mean():.4f}")
    elif mode == "Binomial":
        c1, c2, c3, c4 = st.columns(4)
        n = c1.number_input("n (trials)", min_value=1, value=10, step=1)
        p = c2.number_input("p (success probability)", min_value=0.0, max_value=1.0, value=float(df["Diabetes_binary"].mean()), format="%.4f")
        k = c3.number_input("k", min_value=0, value=2, step=1)
        kind_b = c4.selectbox("Probability", ["P(X = k)", "P(X <= k)", "P(X >= k)", "P(X < k)", "P(X > k)"])
        dist = stats.binom(int(n), p)
        val = {"P(X = k)": dist.pmf(k), "P(X <= k)": dist.cdf(k), "P(X >= k)": dist.sf(k - 1),
               "P(X < k)": dist.cdf(k - 1), "P(X > k)": dist.sf(k)}[kind_b]
        st.metric(kind_b.replace("k", str(int(k))), f"{val:.5f}")
        st.write(f"E(X) = n p = {n * p:.3f}   |   Var(X) = n p (1 - p) = {n * p * (1 - p):.3f}   |   SD = {np.sqrt(n * p * (1 - p)):.3f}")
        figb, axb = plt.subplots(figsize=(6, 3))
        xs = np.arange(0, int(min(n, 40)) + 1)
        axb.bar(xs, dist.pmf(xs), color="#2F6FED")
        axb.set_xlabel("k")
        axb.set_ylabel("P(X = k)")
        st.pyplot(figb)
        plt.close(figb)
    else:
        use_data = st.checkbox("Use mean and SD of a variable from the data", value=True)
        if use_data:
            v = st.selectbox("Variable", numeric_cols, index=numeric_cols.index("BMI") if "BMI" in numeric_cols else 0, key="nv")
            mu, sd = float(df[v].mean()), float(df[v].std(ddof=1))
        else:
            mu = st.number_input("mean", value=0.0)
            sd = st.number_input("standard deviation", min_value=0.0001, value=1.0)
        st.write(f"mean = {mu:.3f}, SD = {sd:.3f}")
        a_ = st.number_input("a", value=float(mu))
        b_ = st.number_input("b", value=float(mu + sd))
        st.metric("P(X < a)", f"{stats.norm.cdf(a_, mu, sd):.5f}")
        st.metric("P(X > b)", f"{stats.norm.sf(b_, mu, sd):.5f}")
        st.metric("P(a < X < b)", f"{stats.norm.cdf(b_, mu, sd) - stats.norm.cdf(a_, mu, sd):.5f}")
        st.write(f"z-score of a = {(a_ - mu) / sd:.3f}, z-score of b = {(b_ - mu) / sd:.3f}")
        if use_data:
            st.write(f"Empirical P(a < X < b) from the data = {((df[v] > a_) & (df[v] < b_)).mean():.5f}  "
                     "(a large gap means the variable is not normal).")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Hypothesis testing lab")
    c1, c2, c3 = st.columns(3)
    test = c1.selectbox("Test", ["One-sample t-test", "Independent t-test (Welch)", "Chi-square test",
                                 "One-way ANOVA", "Pearson correlation", "Spearman correlation"])
    alpha = c2.selectbox("Significance level (alpha)", [0.05, 0.01, 0.10])
    n_s = c3.slider("Random sample size (0 = use all rows)", 0, 20000, 2000, step=500)
    data = df if n_s == 0 or n_s >= len(df) else df.sample(n_s, random_state=42)
    st.caption(f"The test uses {len(data):,} rows.")

    def bmi_index(cols):
        return cols.index("BMI") if "BMI" in cols else 0

    result = None
    if test == "One-sample t-test":
        v = st.selectbox("Numeric variable", numeric_cols, index=bmi_index(numeric_cols), key="t1v")
        mu0 = st.number_input("Hypothesized mean (H0)", value=25.0)
        if st.button("Run test"):
            t, p = stats.ttest_1samp(data[v].dropna(), mu0)
            d = (data[v].mean() - mu0) / data[v].std(ddof=1)
            result = (f"H0: mean of {v} = {mu0:g}.  sample mean = {data[v].mean():.3f}", f"t = {t:.3f}", p, f"Cohen's d = {d:.2f}")
    elif test == "Independent t-test (Welch)":
        v = st.selectbox("Numeric variable", numeric_cols, index=bmi_index(numeric_cols), key="t2v")
        g = st.selectbox("Binary grouping variable", [c for c in df.columns if df[c].nunique() == 2 and c not in ("Group",)],
                         key="t2g")
        if st.button("Run test"):
            lv = sorted(data[g].unique())
            a, b = data.loc[data[g] == lv[0], v], data.loc[data[g] == lv[1], v]
            t, p = stats.ttest_ind(a, b, equal_var=False)
            result = (f"H0: mean of {v} is equal in {g} = {lv[0]} (mean {a.mean():.3f}) and {g} = {lv[1]} (mean {b.mean():.3f})",
                      f"t = {t:.3f}", p, f"difference = {a.mean() - b.mean():.3f}")
    elif test == "Chi-square test":
        x = st.selectbox("Variable 1", cat_cols, index=cat_cols.index("PhysActivity") if "PhysActivity" in cat_cols else 0, key="c1")
        y = st.selectbox("Variable 2", cat_cols, index=cat_cols.index("Diabetes_binary") if "Diabetes_binary" in cat_cols else 0, key="c2")
        if st.button("Run test"):
            tab = pd.crosstab(data[x], data[y])
            chi2, p, dof, exp = stats.chi2_contingency(tab)
            v_ = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))) if min(tab.shape) > 1 else float("nan")
            st.dataframe(tab)
            result = (f"H0: {x} and {y} are independent", f"chi2 = {chi2:.3f}, df = {dof}", p,
                      f"Cramer's V = {v_:.3f}; smallest expected count = {exp.min():.1f}")
    elif test == "One-way ANOVA":
        v = st.selectbox("Numeric variable", numeric_cols, index=bmi_index(numeric_cols), key="a1")
        g = st.selectbox("Grouping variable (3+ groups)", [c for c in cat_cols if df[c].nunique() >= 3],
                         key="a2")
        if st.button("Run test"):
            groups = [x[v].values for _, x in data.groupby(g) if len(x) > 1]
            F, p = stats.f_oneway(*groups)
            grand = data[v].mean()
            eta2 = sum(len(x) * (x.mean() - grand) ** 2 for x in groups) / ((data[v] - grand) ** 2).sum()
            result = (f"H0: mean of {v} is the same in all {g} groups", f"F = {F:.3f}", p, f"eta-squared = {eta2:.3f}")
    else:
        x = st.selectbox("Variable X", numeric_cols, index=bmi_index(numeric_cols), key="r1")
        y = st.selectbox("Variable Y", numeric_cols, index=numeric_cols.index("Diabetes_binary") if "Diabetes_binary" in numeric_cols else 0, key="r2")
        if st.button("Run test"):
            if test == "Pearson correlation":
                r, p = stats.pearsonr(data[x], data[y])
                name = "Pearson r"
            else:
                r, p = stats.spearmanr(data[x], data[y])
                name = "Spearman rho"
            a = abs(r)
            size = "negligible" if a < .1 else "weak" if a < .3 else "moderate" if a < .5 else "strong"
            result = (f"H0: the correlation between {x} and {y} is 0", f"{name} = {r:.4f}", p, f"strength: {size}")

    if result is not None:
        hyp, stat_txt, p, extra = result
        st.write(hyp)
        st.metric("Test statistic", stat_txt)
        st.metric("P-value", f"{p:.4g}")
        st.write(f"**Decision at alpha = {alpha}: {decide(p, alpha)}.**  {extra}")
        if p < alpha:
            st.success(f"The p-value {p:.3g} is below {alpha}, so the data are unlikely under H0: the result is statistically significant.")
        else:
            st.warning(f"The p-value {p:.3g} is not below {alpha}, so there is not enough evidence against H0.")
        st.caption("With very large samples tiny effects become significant: read the effect size too. "
                   "Association does not prove causation.")
