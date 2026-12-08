# python3 -m frontend.static.eda_plots
"""eda pictures"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

SILVER_PATH = "data/silver/flights_clean.csv"
DAILY_PATH = "reports/daily_delay.csv"
FIG_DIR = "frontend/static/figures"
SEED = 42

sns.set_theme(style="whitegrid", font_scale=1.3)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    # load
    df = pd.read_csv(SILVER_PATH)
    t = pd.to_datetime(df["time_hour"])
    df["month"], df["hour"] = t.dt.month, t.dt.hour
    df["late"] = (df["arr_delay"] > 15).astype(int)
    small = df.sample(3000, random_state=SEED)   # less points

    # line
    daily = pd.read_csv(DAILY_PATH, index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    daily.plot(ax=ax)
    ax.set(title="Mean arrival delay per day", xlabel="date", ylabel="delay (min)")
    save(fig, "line_daily_delay.png")

    # bar sorted with numbers
    m = df.groupby("carrier")["arr_delay"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(m.index, m.values, label="mean delay")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title="Mean arrival delay by carrier", xlabel="delay (min)", ylabel="carrier")
    ax.legend()
    save(fig, "bar_airline_sorted.png")

    # grouped + stacked bar
    g = df.groupby(["month", "origin"])["arr_delay"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    g.plot.bar(ax=ax, rot=0)
    ax.set(title="Mean arrival delay by month (grouped)", xlabel="month", ylabel="delay (min)")
    save(fig, "bar_grouped_month_origin.png")

    s = df.groupby(["month", "origin"]).size().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    s.plot.bar(ax=ax, stacked=True, rot=0)
    ax.set(title="Flights per month (stacked)", xlabel="month", ylabel="flights")
    save(fig, "bar_stacked_month_origin.png")

    # count
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.countplot(data=df, x="carrier", order=df["carrier"].value_counts().index, ax=ax, label="flights")
    ax.set(title="Flights per carrier", xlabel="carrier", ylabel="flights")
    ax.legend()
    save(fig, "count_carrier.png")

    # pie
    share = df["origin"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(share, labels=share.index, autopct="%.2f%%")
    ax.legend(title="origin")
    ax.set_title("Share of flights by airport")
    save(fig, "pie_origin.png")

    # histogram + kde
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(df["arr_delay"].clip(-60, 180), bins=60, kde=True, ax=ax, label="flights")
    ax.set(title="Arrival delay", xlabel="delay (min)", ylabel="flights")
    ax.legend()
    save(fig, "hist_kde_arr_delay.png")

    # density
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.kdeplot(data=small, x="arr_delay", hue="origin", clip=(-60, 180), ax=ax)
    ax.set(title="Arrival delay density by airport", xlabel="delay (min)", ylabel="density")
    save(fig, "density_origin.png")

    # pair plot
    pg = sns.pairplot(small[["dep_delay", "arr_delay", "distance", "origin"]], hue="origin", plot_kws={"s": 8})
    pg.figure.suptitle("Pair plot", y=1.02)
    pg.savefig(os.path.join(FIG_DIR, "pair_plot.png"), dpi=150)
    plt.close(pg.figure)

    # heatmap
    corr = df[["dep_delay", "arr_delay", "air_time", "distance", "hour", "month"]].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set(title="Correlation heatmap", xlabel="feature", ylabel="feature")
    save(fig, "heatmap_corr.png")

    # qq
    fig, ax = plt.subplots(figsize=(7, 5))
    (th, ob), (slope, inter, r) = stats.probplot(small["arr_delay"], dist="norm")
    ax.scatter(th, ob, s=6, label="flights")
    ax.plot(th, slope * th + inter, color="red", label="normal line")
    ax.set(title=f"Q-Q plot of arr_delay (r = {r:.2f})", xlabel="theoretical quantiles", ylabel="observed")
    ax.legend()
    save(fig, "qq_arr_delay.png")

    # box + violin
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(data=df, x="carrier", y="arr_delay", showfliers=False, ax=ax)
    ax.set(title="Arrival delay by carrier (no outliers)", xlabel="carrier", ylabel="delay (min)")
    save(fig, "box_carrier.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.violinplot(data=small, x="origin", y="arr_delay", hue="origin", legend=True, ax=ax)
    ax.set(title="Arrival delay by airport", xlabel="origin", ylabel="delay (min)", ylim=(-80, 150))
    save(fig, "violin_origin.png")

    # area
    a = df.groupby(["hour", "origin"]).size().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    a.plot.area(ax=ax)
    ax.set(title="Flights per hour (area)", xlabel="hour", ylabel="flights")
    save(fig, "area_hour.png")

    # joint kde + scatter
    for kind in ["kde", "scatter"]:
        j = sns.jointplot(data=small, x="dep_delay", y="arr_delay", kind=kind, xlim=(-30, 200), ylim=(-60, 200))
        j.ax_joint.set(xlabel="departure delay (min)", ylabel="arrival delay (min)")
        j.figure.suptitle(f"Departure vs arrival delay ({kind})", y=1.02)
        j.savefig(os.path.join(FIG_DIR, f"joint_{kind}.png"), dpi=150)
        plt.close(j.figure)

    # 3d + contour
    grid = df[df["hour"].between(5, 22)].groupby(["hour", "month"])["arr_delay"].mean().unstack()
    M, H = np.meshgrid(grid.columns, grid.index)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(M, H, grid.values, cmap="viridis")
    ax.set(title="Mean delay by hour and month (3D)", xlabel="month", ylabel="hour", zlabel="delay (min)")
    save(fig, "surface_3d.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    c = ax.contourf(M, H, grid.values, cmap="viridis")
    fig.colorbar(c, label="delay (min)")
    ax.set(title="Mean delay by hour and month (contour)", xlabel="month", ylabel="hour")
    ax.set_axisbelow(False)   # grid on top
    save(fig, "contour_hour_month.png")

    # story: 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    df.groupby("hour")["arr_delay"].mean().plot(ax=axes[0, 0], label="mean delay")
    axes[0, 0].set(title="1. Worse later in the day", xlabel="hour", ylabel="delay (min)")
    df.groupby("month")["arr_delay"].mean().plot(ax=axes[0, 1], label="mean delay")
    axes[0, 1].set(title="2. Worst in summer + December", xlabel="month", ylabel="delay (min)")
    df.groupby("origin")["late"].mean().plot.bar(ax=axes[1, 0], rot=0, label="share late")
    axes[1, 0].set(title="3. EWR is late most often", xlabel="origin", ylabel="share late")
    axes[1, 1].scatter(small["dep_delay"], small["arr_delay"], s=6, label="flights")
    axes[1, 1].set(title="4. Late departure = late arrival", xlabel="departure delay (min)", ylabel="arrival delay (min)")
    for ax in axes.flat:
        ax.legend()
    fig.suptitle("When flights run late")
    save(fig, "story_subplots.png")

    print(f"saved to {FIG_DIR}")
