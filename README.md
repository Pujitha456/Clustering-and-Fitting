import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
import os
CSV_PATH = "/Mall_Customers.csv" if os.path.exists("/Mall_Customers.csv") else "/content/Mall_Customers.csv"

CLUSTER_COLS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
CLUSTER_X, CLUSTER_Y = "Annual Income (k$)", "Spending Score (1-100)"

HIST_COL = "Age"
CATEGORY_COL = "Gender"
CATEGORY_VALUE_COL = "Spending Score (1-100)"

FIT_X, FIT_Y = "Age", "Spending Score (1-100)"

K_RANGE = range(2, 11)
CHOSEN_K = None
POLY_DEGREE = 1
RANDOM_STATE = 42
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15,
                     "axes.titlesize": 16, "legend.fontsize": 12})

df = pd.read_csv(CSV_PATH)
needed = set(CLUSTER_COLS + [HIST_COL, FIT_X, FIT_Y])
if CATEGORY_COL:
    needed.add(CATEGORY_COL)
if CATEGORY_VALUE_COL:
    needed.add(CATEGORY_VALUE_COL)
df = df[list(needed)].dropna().drop_duplicates().reset_index(drop=True)


z = np.abs((df[CLUSTER_COLS] - df[CLUSTER_COLS].mean()) / df[CLUSTER_COLS].std())
df = df[(z < 3).all(axis=1)].reset_index(drop=True)
print(f"Rows after cleaning: {len(df)}")
print(df[CLUSTER_COLS].describe().round(2))


fig, axes = plt.subplots(1, 2 if CATEGORY_COL else 1,
                         figsize=(12 if CATEGORY_COL else 7, 5))
axes = np.atleast_1d(axes)
sns.histplot(df[HIST_COL], bins=30, kde=True, ax=axes[0], color="steelblue")
axes[0].axvline(df[HIST_COL].mean(), color="red", ls="--",
                label=f"Mean = {df[HIST_COL].mean():.2f}")
axes[0].axvline(df[HIST_COL].median(), color="green", ls=":",
                label=f"Median = {df[HIST_COL].median():.2f}")
axes[0].set_xlabel(HIST_COL); axes[0].set_ylabel("Count")
axes[0].set_title(f"Distribution of {HIST_COL}"); axes[0].legend()
if CATEGORY_COL:
    top = (df.groupby(CATEGORY_COL)[CATEGORY_VALUE_COL].mean()
             .sort_values(ascending=False).head(10))
    top.plot.bar(ax=axes[1], color="darkorange")
    axes[1].set_ylabel(f"Mean {CATEGORY_VALUE_COL}")
    axes[1].set_title(f"Mean {CATEGORY_VALUE_COL} by {CATEGORY_COL}")
plt.tight_layout(); plt.savefig("plot1_distribution.png", dpi=200); plt.show()
print(f"{HIST_COL}: skew = {df[HIST_COL].skew():.2f}, std = {df[HIST_COL].std():.2f}")


corr = df[CLUSTER_COLS].corr()
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Correlation matrix")
plt.tight_layout(); plt.savefig("plot2_heatmap.png", dpi=200); plt.show()


X = df[CLUSTER_COLS].values
X_train, X_test = train_test_split(X, test_size=0.2, random_state=RANDOM_STATE)
scaler = StandardScaler().fit(X_train)
Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)


inertias, sils = [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs_train)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xs_train, km.labels_))
best_k = list(K_RANGE)[int(np.argmax(sils))]
k = CHOSEN_K or best_k

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(list(K_RANGE), inertias, "o-"); ax[0].axvline(k, color="red", ls="--")
ax[0].set_xlabel("Number of clusters k"); ax[0].set_ylabel("Inertia")
ax[0].set_title("Elbow plot")
ax[1].plot(list(K_RANGE), sils, "s-", color="green"); ax[1].axvline(k, color="red", ls="--")
ax[1].set_xlabel("Number of clusters k"); ax[1].set_ylabel("Silhouette score")
ax[1].set_title("Silhouette plot")
plt.tight_layout(); plt.savefig("plot3_elbow_silhouette.png", dpi=200); plt.show()
print(f"Best silhouette k = {best_k} ({max(sils):.3f}); using k = {k}")


km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs_train)
centres = scaler.inverse_transform(km.cluster_centers_)       # back-scaled
ix, iy = CLUSTER_COLS.index(CLUSTER_X), CLUSTER_COLS.index(CLUSTER_Y)
colours = plt.cm.tab10(np.arange(k))

plt.figure(figsize=(9, 7))
for c in range(k):
    m = km.labels_ == c
    plt.scatter(X_train[m, ix], X_train[m, iy], s=18, alpha=0.5, color=colours[c],
                label=f"Cluster {c}: centre ({centres[c, ix]:.1f}, {centres[c, iy]:.1f})")
    plt.scatter(centres[c, ix], centres[c, iy], marker="X", s=250,
                color=colours[c], edgecolor="black", linewidth=1.5)


new_pts = X_test[:6]
new_lab = km.predict(scaler.transform(new_pts))
for j, (p, lab) in enumerate(zip(new_pts, new_lab)):
    plt.scatter(p[ix], p[iy], marker="*", s=350, color=colours[lab],
                edgecolor="black", linewidth=1.5)
    plt.annotate(f"New {j+1}→C{lab}", (p[ix], p[iy]), textcoords="offset points",
                 xytext=(8, 8), fontsize=11, weight="bold")
plt.xlabel(CLUSTER_X); plt.ylabel(CLUSTER_Y)
plt.title(f"K-means (k={k}): clusters, centres (X) and unseen predictions (★)")
plt.legend(loc="best"); plt.tight_layout()
plt.savefig("plot4_clusters.png", dpi=200); plt.show()
print("Cluster sizes:", np.bincount(km.labels_))
print("Unseen predictions:", list(zip(range(1, 7), new_lab)))


x = df[FIT_X].values; y = df[FIT_Y].values
xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=RANDOM_STATE)

def design(v):
    return np.vander(v, POLY_DEGREE + 1, increasing=True)

model = sm.OLS(ytr, design(xtr)).fit()
grid = np.linspace(x.min(), x.max(), 200)
pred = model.get_prediction(design(grid)).summary_frame(alpha=0.05)


bins = pd.qcut(xtr, 10, duplicates="drop")
b = pd.DataFrame({"x": xtr, "y": ytr}).groupby(bins, observed=True).agg(
    x=("x", "mean"), y=("y", "mean"), se=("y", lambda s: s.std() / np.sqrt(len(s))))

plt.figure(figsize=(9, 6.5))
plt.scatter(xtr, ytr, s=12, alpha=0.3, color="grey", label="Training data")
plt.errorbar(b["x"], b["y"], yerr=b["se"], fmt="o", color="black",
             capsize=4, label="Binned mean ± SE")
plt.plot(grid, pred["mean"], color="red", lw=2,
         label=f"Fit (R² = {model.rsquared:.2f})")
plt.fill_between(grid, pred["mean_ci_lower"], pred["mean_ci_upper"],
                 color="red", alpha=0.3, label="95% confidence interval")


idx = np.argsort(xte)[:: max(1, len(xte) // 5)][:5]
xn = xte[idx]
pn = model.get_prediction(design(xn)).summary_frame(alpha=0.05)
plt.errorbar(xn, pn["mean"], yerr=[pn["mean"] - pn["obs_ci_lower"],
                                   pn["obs_ci_upper"] - pn["mean"]],
             fmt="D", color="blue", markersize=8, capsize=5,
             label="Predictions ± 95% PI")
plt.xlabel(FIT_X); plt.ylabel(FIT_Y); plt.title(f"{FIT_Y} vs {FIT_X}: fit and predictions")
plt.legend(); plt.tight_layout(); plt.savefig("plot5_fit.png", dpi=200); plt.show()

print(f"\nFit coefficients: {model.params.round(4)}")
print(f"R² = {model.rsquared:.3f}, p-values = {model.pvalues.round(4)}")
for xi, m, lo, hi in zip(xn, pn["mean"], pn["obs_ci_lower"], pn["obs_ci_upper"]):
    print(f"x = {xi:.2f} -> predicted {m:.2f} (95% PI {lo:.2f} to {hi:.2f})")
print("\nDone. Use the saved PNG files in your report.")


try:
    from google.colab import files
    for f in ["plot1_distribution.png", "plot2_heatmap.png", "plot3_elbow_silhouette.png",
              "plot4_clusters.png", "plot5_fit.png"]:
        files.download(f)
except ImportError:
    pass
