import calendar
import json

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import mplcursors
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.colors import CenteredNorm, LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
from matplotlib.widgets import Button

BASELINE_SEASONS = 10
MIN_DAYS = 20
START = "1968-01"
SEASONS = list(range(1957, 2026))
STATIONS = [
    "SN94800",
    "SN93700",
    "SN90450",
    "SN89350",
    "SN83300",
    "SN77850",
    "SN71550",
    "SN73800",
    "SN63420",
    "SN66850",
    "SN50540",
    "SN54600",
    "SN47300",
    "SN25540",
    "SN5350",
    "SN1650",
    "SN18700",
    "SN14550",
    "SN42650",
    "SN38600",
]

MAIN = "#1f2933"
SECONDARY = "#5f6b76"
EDGE = "#4a5560"
SMALL = 6.5
TITLE = dict(fontsize=9, fontweight="bold", color=MAIN)
SUBTITLE = dict(fontsize=8, color=SECONDARY)


# Date helpers
def season_of(year, month):
    return year - (month < 7)


def year_of(season, month):
    return season + (month < 7)


def season_label(s):
    return f"{s}/{(s + 1) % 100:02d}"


# Prep data
with open("data/stations.json") as f:
    station_info = {s["id"]: s for s in json.load(f)["data"]}
names = [station_info[sid]["shortName"] for sid in STATIONS]
lons, lats = zip(*(station_info[sid]["geometry"]["coordinates"] for sid in STATIONS))


def station_label(sid):
    s = station_info[sid]
    return f"{s['shortName']} ({s['masl']} MASL)"


snow_daily = pd.read_csv("data/snow_daily.csv", parse_dates=["date"])
# -3 = could not be measured (missing), -1 = bare ground or patchy snow (0 cm)
raw = snow_daily["snow_depth_cm"]
snow_daily["depth"] = raw.mask(raw == -3).clip(lower=0)

period = pd.date_range(snow_daily["date"].min(), snow_daily["date"].max(), freq="D")
coverage = (
    snow_daily.groupby("station_id")["depth"].count() / len(period)
).sort_values()


def fill_gaps(g):
    g = g.sort_values("date").set_index("date")
    g = g.reindex(pd.date_range(g.index[0], g.index[-1], freq="D"))
    was_missing = g["depth"].isna()
    g["depth"] = g["depth"].interpolate(limit=6, limit_area="inside")
    g["interpolated"] = was_missing & g["depth"].notna()
    return g


snow_daily = (
    snow_daily.groupby("station_id")[["date", "depth"]]
    .apply(fill_gaps)
    .rename_axis(["station_id", "date"])
    .reset_index()
)

# Date-derived columns. Computed after filling so new rows get them too
dates = snow_daily["date"]
snow_daily["mm_year"] = dates.dt.strftime("%Y-%m")
snow_daily["season"] = season_of(dates.dt.year, dates.dt.month)
snow_daily["day"] = dates.dt.strftime("%m-%d")

# Heat map columns (remove Feb 29)
DAYS = sorted(
    (md for md in snow_daily["day"].unique() if md != "02-29"),
    key=lambda md: (md < "07", md),
)

MONTH_COLS = {
    m: [i for i, md in enumerate(DAYS) if int(md[:2]) == m] for m in range(1, 13)
}

# Monthly mean snow depth per station
monthly = snow_daily.groupby(["mm_year", "station_id"])["depth"].agg(["mean", "count"])
monthly.loc[monthly["count"] < MIN_DAYS, "mean"] = np.nan
mm_year = monthly["mean"].unstack()[STATIONS]

# Baseline
periods = pd.PeriodIndex(mm_year.index, freq="M")
cal_month = periods.month.to_numpy()
season = season_of(periods.year, periods.month).to_numpy()

baseline = {}
baseline_start = {}
for sid in STATIONS:
    col = mm_year[sid]
    first = season[col.notna().to_numpy()].min()
    in_window = (season >= first) & (season < first + BASELINE_SEASONS)
    baseline[sid] = col[in_window].groupby(cal_month[in_window]).mean()
    baseline_start[sid] = first
baseline = pd.DataFrame(baseline).reindex(range(1, 13))  # rows: calendar month 1-12

# Difference
expected = baseline.loc[cal_month].set_axis(mm_year.index)
anomaly = mm_year - expected

# Start from START month
frames = mm_year.loc[START:].index


def build_grid(ids):
    d = snow_daily[snow_daily["station_id"].isin(ids or STATIONS)]
    return d.pivot_table(
        index="season", columns="day", values="depth", aggfunc="mean"
    ).reindex(index=SEASONS, columns=DAYS)


# Draw map and heatmap
plt.rcParams["hatch.linewidth"] = 0.3
fig, (geo_ax, hax) = plt.subplots(
    1,
    2,
    figsize=(14, 7),
    dpi=100,
    gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.15},
)
fig.subplots_adjust(bottom=0.13, top=0.84)


# Title helper
def heading(axis, y, text, **kw):
    tr = blended_transform_factory(axis.transAxes, fig.transFigure)
    return axis.text(0, y, text, transform=tr, ha="left", va="baseline", **kw)


heading(
    geo_ax,
    0.955,
    "Snow depth in Norway, 1957/58-2025/26",
    fontsize=13,
    fontweight="bold",
    color=MAIN,
)
heading(
    geo_ax,
    0.925,
    "Is there less snow than there used to be? Monthly change at 20 weather stations "
    "(left) and daily snow depth for every season (right).",
    **SUBTITLE,
)

# Map
gpd.read_file("data/norway_region.geojson").plot(
    ax=geo_ax, facecolor="#dfe3e8", edgecolor=EDGE, linewidth=0.5
)

cmap = LinearSegmentedColormap.from_list(
    "snow_change", ["#b2182b", "#ef8a62", "#bdbdbd", "#67a9cf", "#2166ac"]
)

cmap.set_bad("white", alpha=0)
halfrange = np.nanpercentile(np.abs(anomaly.loc[frames].to_numpy()), 95)

# Hatched
nodata = geo_ax.scatter(
    lons,
    lats,
    s=36,
    facecolor="white",
    edgecolor=EDGE,
    linewidth=0.5,
    hatch="//////////",
    hatchcolor=SECONDARY,
    zorder=2.9,
)

pts = geo_ax.scatter(
    lons,
    lats,
    c=anomaly.loc[frames[0]].to_numpy(),
    cmap=cmap,
    norm=CenteredNorm(vcenter=0, halfrange=halfrange),
    plotnonfinite=True,
    s=36,
    edgecolor=EDGE,
    linewidth=0.5,
    zorder=3,
    picker=5,
)

cbar = fig.colorbar(
    pts,
    cax=geo_ax.inset_axes([0.6, 0.12, 0.32, 0.022]),
    orientation="horizontal",
    extend="both",
)

cbar.ax.tick_params(labelsize=SMALL)  # drop cbar.set_label(...)

geo_ax.legend(
    [nodata],
    ["No data"],
    title="Mean snow depth vs station's first 10 seasons (cm)\nred = less snow, blue = more",
    alignment="left",
    loc="upper left",
    bbox_to_anchor=(0, -2.2),
    bbox_transform=cbar.ax.transAxes,
    frameon=False,
    fontsize=SMALL,
    title_fontsize=SMALL,
    handlelength=0.8,
    handletextpad=0.4,
    borderaxespad=0,
    borderpad=0,
)

for sid, lon, lat, name in zip(STATIONS, lons, lats, names):
    left = sid == "SN63420"
    geo_ax.annotate(
        name,
        (lon, lat),
        xytext=(-5 if left else 5, 3),
        textcoords="offset points",
        ha="right" if left else "left",
        fontsize=SMALL,
        color=MAIN,
        zorder=4,
        path_effects=[pe.withStroke(linewidth=2, foreground="white")],
    )

geo_ax.set_xlim(4, 31.5)
geo_ax.set_ylim(57.8, 71.3)
geo_ax.axis("off")

heading(geo_ax, 0.885, "Change from each station's first 10 seasons", **TITLE)
month_title = heading(geo_ax, 0.862, "", **SUBTITLE)  # set by show()

play_button = Button(
    geo_ax.inset_axes([0, -0.07, 0.12, 0.045]),
    "Pause",
    color="#67a9cf",
    hovercolor="#9ecae1",
)
play_button.label.set_fontsize(7)

geo_ax.text(
    0.14,
    -0.0475,
    "Click a station to filter the heatmap (click again to deselect).\n"
    "Click the heatmap to jump the map to that month. "
    "Earlier cells go to January 1968, where the map starts.",
    transform=geo_ax.transAxes,
    va="center",
    fontsize=7,
    color=SECONDARY,
)

# Heatmap
depth = snow_daily["depth"]
cmap_heat = plt.get_cmap("Blues").copy()
cmap_heat.set_bad("white", alpha=0)

im = hax.imshow(
    np.full((len(SEASONS), len(DAYS)), np.nan),
    aspect="auto",
    interpolation="nearest",
    cmap=cmap_heat,
    norm=PowerNorm(gamma=0.5, vmin=0, vmax=np.nanpercentile(depth[depth > 0], 95)),
)
hax.set_box_aspect(1.3)
hax.patch.set_hatch("////")
hax.patch.set_hatchcolor(SECONDARY)
hcbar = fig.colorbar(im, ax=hax, fraction=0.03, pad=0.02, shrink=0.6, extend="max")
hcbar.set_label("Snow depth (cm)", fontsize=SMALL)
hcbar.ax.tick_params(labelsize=SMALL)

hax.set_xticks([cols[0] for cols in MONTH_COLS.values()], calendar.month_abbr[1:])
hax.set_yticks(range(0, len(SEASONS), 3), map(season_label, SEASONS[::3]))
hax.tick_params(labelsize=SMALL, length=2)


heading(hax, 0.885, "Daily snow depth by season", **TITLE)
heat_subtitle = heading(hax, 0.862, "", **SUBTITLE)  # set by update_heatmap()

span_legend = hax.scatter(
    [], [], marker="|", s=12, color=MAIN, linewidths=0.8, zorder=3
)
hatch_legend = Patch(
    facecolor="white",
    edgecolor=SECONDARY,
    hatchcolor=SECONDARY,
    hatch="//////",
    linewidth=0.5,
)
hax.legend(
    [span_legend, hatch_legend],
    [
        "Start and end of the longest snow-covered spell (≥ 1 cm) in each season",
        "No data (not measured and not interpolated)",
    ],
    loc="upper left",
    bbox_to_anchor=(0, -0.045),
    borderaxespad=0,
    handlelength=1.4,
    handleheight=1.1,
    handletextpad=0.5,
    markerscale=1.5,
    fontsize=SMALL,
    labelcolor=SECONDARY,
    frameon=False,
)

hax.text(
    0,
    -0.105,
    "Up to 6 consecutive missing days are filled by linear interpolation (marked in the tooltip).\n"
    "A station with no value on a day is left out of that day's mean.",
    transform=hax.transAxes,
    va="top",
    fontsize=SMALL,
    color=SECONDARY,
)

# Outline current year month
row_box = Rectangle((0, 0), 0, 0, fill=False, edgecolor=MAIN, linewidth=0.6, zorder=4)
month_box = Rectangle((0, 0), 0, 0, fill=False, edgecolor=MAIN, linewidth=1.6, zorder=5)
hax.add_patch(row_box)
hax.add_patch(month_box)


def season_span(row):
    best = ()
    start = None
    for day, depth in enumerate(row):
        if depth >= 1:
            if start is None:
                start = day
            if not best or day - start > best[1] - best[0]:
                best = (start, day)
        else:
            start = None
    return best


# Animation and interactivity
selected = []
pos = {"i": 0}
playing = {"on": True}


def tooltip_text(i):
    month = frames[pos["i"]]
    sid = STATIONS[i]
    header = station_label(sid)
    d = mm_year.loc[month, sid]
    if pd.isna(d):
        return f"{header}\n{month}: no data"
    # The baseline is per calendar month -> it changes as the animation moves on
    b = baseline.loc[int(month[5:]), sid]
    month_name = pd.Period(month, freq="M").strftime("%B")
    text = f"{header}\n{month}: {d:.1f} cm"
    if pd.isna(b):
        return text + f"\nNo {month_name} baseline"
    start = baseline_start[sid]
    return (
        text
        + f"\n{month_name} average {start}-{start + BASELINE_SEASONS}: {b:.1f} cm"
        + f"\nDifference: {d - b:+.1f} cm"
    )


def heat_text(sel):
    r, c = sel.index
    season, md = SEASONS[r], DAYS[c]
    year = year_of(season, int(md[:2]))
    date = pd.Timestamp(f"{year}-{md}")
    v = im.get_array()[r, c]  # read from the image, so it matches what's drawn
    if np.ma.is_masked(v):
        value = "no data"
    else:
        d = snow_daily[
            (snow_daily["season"] == season)
            & (snow_daily["day"] == md)
            & (snow_daily["depth"].notna())
            & (snow_daily["station_id"].isin(selected or STATIONS))
        ]
        n = d["interpolated"].sum()
        total = len(d)
        if n == total:
            source = "interpolated"
        else:
            source = f"{n} of {total} interpolated"
        value = f"{v:.1f} cm ({source})"

    sel.annotation.set_text(f"{date:%d %b %Y}\nSeason {season_label(season)}\n{value}")
    sel.annotation.set_fontsize(7)


map_cursor = mplcursors.cursor(pts, hover=mplcursors.HoverMode.Transient)
map_cursor.connect("add", lambda sel: sel.annotation.set_text(tooltip_text(sel.index)))
mplcursors.cursor(im, hover=mplcursors.HoverMode.Transient).connect("add", heat_text)


def update_heatmap():
    arr = build_grid(selected).to_numpy()
    im.set_data(arr)

    marks = []
    for r, row in enumerate(arr):
        for c in season_span(row):
            marks.append((c, r))
    if not marks:
        marks = np.empty((0, 2))

    span_legend.set_offsets(marks)
    if not selected:
        heat_subtitle.set_text(f"Mean of all {len(STATIONS)} stations")
    elif len(selected) == 1:
        heat_subtitle.set_text(station_label(selected[0]))
    else:
        heat_subtitle.set_text(f"Mean of {len(selected)} selected stations")

    # show which stations are selected on the map
    pts.set_edgecolors(["black" if s in selected else EDGE for s in STATIONS])
    pts.set_linewidths([1.8 if s in selected else 0.5 for s in STATIONS])
    fig.canvas.draw_idle()


def show_month(year_month):
    p = pd.Period(year_month, freq="M")
    pts.set_array(anomaly.loc[year_month].to_numpy())
    month_title.set_text(p.strftime("%B %Y"))

    for sel in map_cursor.selections:
        sel.annotation.set_text(tooltip_text(sel.index))

    r = SEASONS.index(season_of(p.year, p.month))
    cols = MONTH_COLS[p.month]
    row_box.set_bounds(-0.5, r - 0.5, len(DAYS), 1)
    month_box.set_bounds(cols[0] - 0.5, r - 0.5, len(cols), 1)


def on_pick(event):
    if event.artist is not pts:
        return
    sid = STATIONS[event.ind[0]]
    if sid in selected:
        selected.remove(sid)
    else:
        selected.append(sid)
    update_heatmap()


def on_heatmap_click(event):
    if event.inaxes is not hax or event.button != 1:
        return
    # zoom tool active -> don't jump to a month
    if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode:
        return
    r, c = round(event.ydata), round(event.xdata)
    if not (0 <= r < len(SEASONS) and 0 <= c < len(DAYS)):
        return
    month = int(DAYS[c][:2])
    year = year_of(SEASONS[r], month)
    pos["i"] = min(frames.searchsorted(f"{year}-{month:02d}"), len(frames) - 1)
    show_month(frames[pos["i"]])
    fig.canvas.draw_idle()


def toggle_play(event):
    playing["on"] = not playing["on"]
    if playing["on"]:
        ani.resume()
    else:
        ani.pause()
    play_button.label.set_text("Pause" if playing["on"] else "Play")
    fig.canvas.draw_idle()


def frame_months():
    while True:
        yield frames[pos["i"]]
        pos["i"] = (pos["i"] + 1) % len(frames)


fig.canvas.mpl_connect("pick_event", on_pick)
fig.canvas.mpl_connect("button_press_event", on_heatmap_click)
play_button.on_clicked(toggle_play)

update_heatmap()
show_month(frames[0])
ani = FuncAnimation(
    fig, show_month, frames=frame_months, interval=500, cache_frame_data=False
)

fig.savefig("norway_map.png", bbox_inches="tight")
plt.show()
