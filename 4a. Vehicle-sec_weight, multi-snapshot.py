import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# LOAD DATA (MERGE ALL SHEETS)
# =========================
all_sheets = pd.read_excel(
    "2.cross_test2_pivoted.xlsx",
    sheet_name=None
)

df = pd.concat(
    all_sheets.values(),
    ignore_index=True
)

df = df.drop_duplicates()

traj = pd.read_excel("3.trajectory_1s_final.xlsx")

df.columns = df.columns.str.strip()
traj.columns = traj.columns.str.strip()

# =========================
# CLEAN TRAJECTORY
# =========================
traj = traj.groupby(
    ["Track ID", "Time [s]"],
    as_index=False
).agg({
    "step_distance": "sum",
    "Speed [km/h]": "mean"
})

# =========================
# VEHICLE DATA
# =========================
veh = df.groupby("Track ID").agg({
    "Entry Time [s]": "first",
    "Exit Time [s]": "first",
    "Traveled Dist. [m]": "first"
}).reset_index()

veh["travel_time"] = (
    veh["Exit Time [s]"] -
    veh["Entry Time [s]"]
)

veh = veh[veh["travel_time"] > 0]

road_length = veh["Traveled Dist. [m]"].mean()
road_length_km = road_length / 1000

print(f"Road segment length: {round(road_length, 2)} m ({round(road_length_km, 4)} km)")

veh["sms_kmh"] = (
    road_length /
    veh["travel_time"]
) * 3.6

# =========================
# SCALE FACTOR
# =========================
check = traj.groupby("Track ID").agg({
    "step_distance": "sum"
}).reset_index()

merged = check.merge(veh, on="Track ID")

scale_factor = (
    merged["Traveled Dist. [m]"].sum() /
    merged["step_distance"].sum()
)

traj["step_distance"] *= scale_factor

# =========================
# INTERVALS (5 MIN)
# =========================
t_min = int(veh["Entry Time [s]"].min())
t_max = int(veh["Exit Time [s]"].max())

start = (t_min // 300) * 300

intervals = []
labels = []

while start + 300 <= t_max:
    intervals.append((start, start + 300))
    labels.append(f"{start}-{start+300}s")
    start += 300

# =========================
# HELPER
# =========================
def compute_sms(sub):
    if len(sub) == 0:
        return np.nan, 0

    sms = (
        road_length /
        sub["travel_time"].mean()
    ) * 3.6

    return sms, len(sub)

# =========================
# M3 (3 SNAPSHOT DENSITY)
# =========================
def compute_m3_snapshot(t0, t1, window):

    speeds = []
    weights = []

    n_sub = int(300 / window)

    for i in range(n_sub):

        s0 = t0 + i * window
        s1 = s0 + window

        entry = len(veh[
            (veh["Entry Time [s]"] >= s0) &
            (veh["Entry Time [s]"] < s1)
        ])

        exit_ = len(veh[
            (veh["Exit Time [s]"] >= s0) &
            (veh["Exit Time [s]"] < s1)
        ])

        q = (entry + exit_) / (2 * window)

        times = [s0, s0 + window/2, s1 - 1]

        densities = []
        snapshot_counts = []

        for ts in times:

            snap = traj[
                np.isclose(traj["Time [s]"], ts, atol=0.5)
            ]

            n = snap["Track ID"].nunique()

            if n > 0:
                densities.append(n / road_length_km)
                snapshot_counts.append(n)

        if len(densities) > 0:
            k = np.average(densities, weights=snapshot_counts)
        else:
            k = 0

        if k > 0:
            u = (q / k) * 3600

            avg_vehicles = np.mean(snapshot_counts)
            vehicle_seconds = avg_vehicles * window

            speeds.append(u)
            weights.append(vehicle_seconds)

    if len(speeds) > 0:
        return np.average(speeds, weights=weights), sum(weights)

    return np.nan, 0

# =========================
# M4 (SPOT SPEED)
# =========================
def compute_m4_15(t0, t1):

    sub_speeds = []
    sub_weights = []

    for i in range(20):

        s0 = t0 + i * 15
        s1 = s0 + 15

        times = [s0, s0 + 7.5, s1 - 1]

        snap_speeds = []
        snap_counts = []

        for ts in times:

            snap = traj[
                np.isclose(traj["Time [s]"], ts, atol=0.5)
            ]

            if len(snap) > 0:
                snap_speeds.append(snap["Speed [km/h]"].mean())
                snap_counts.append(len(snap))

        if len(snap_speeds) > 0:
            sub_speeds.append(
                np.average(snap_speeds, weights=snap_counts)
            )
            sub_weights.append(sum(snap_counts))

    if len(sub_speeds) > 0:
        return np.average(sub_speeds, weights=sub_weights), len(sub_weights)

    return np.nan, 0

# =========================
# MAIN LOOP (FINAL LOGIC WITH OVERLAP)
# =========================
summary = []

for (t0, t1), label in zip(intervals, labels):

    # M1 (fully inside)
    m1 = veh[
        (veh["Entry Time [s]"] >= t0) &
        (veh["Exit Time [s]"] <= t1)
    ]
    m1_avg, _ = compute_sms(m1)

    # M1-1 (ENTRY-based, includes M1)
    m11 = veh[
        (veh["Entry Time [s]"] >= t0) &
        (veh["Entry Time [s]"] < t1)
    ]
    m11_avg, _ = compute_sms(m11)

    # M1-2 (EXIT-based, includes M1)
    m12 = veh[
        (veh["Exit Time [s]"] > t0) &
        (veh["Exit Time [s]"] <= t1)
    ]
    m12_avg, _ = compute_sms(m12)

    # M1-C (overlapping weighting)
    vals = [
        (m1_avg, len(m1)),
        (m11_avg, len(m11)),
        (m12_avg, len(m12))
    ]

    vals = [(v, n) for v, n in vals if not np.isnan(v) and n > 0]

    if len(vals) > 0:
        m1c_avg = np.average(
            [v for v, _ in vals],
            weights=[n for _, n in vals]
        )
    else:
        m1c_avg = np.nan

    # M1-3
    if len(m1) > 0:
        mid_tt = (
            m1["Exit Time [s]"].mean() -
            m1["Entry Time [s]"].mean()
        )

        m13_avg = (
            (road_length / mid_tt) * 3.6
            if mid_tt > 0 else np.nan
        )
    else:
        m13_avg = np.nan

    # M2
    traj_int = traj[
        (traj["Time [s]"] >= t0) &
        (traj["Time [s]"] < t1)
    ]

    total_dist = traj_int["step_distance"].sum()
    total_time = len(traj_int)

    m2_avg = (
        (total_dist / total_time) * 3.6
        if total_time > 0 else np.nan
    )

    # M3, M4
    m3_30, _ = compute_m3_snapshot(t0, t1, 30)
    m3_15, _ = compute_m3_snapshot(t0, t1, 15)
    m4_15, _ = compute_m4_15(t0, t1)

    summary.append({
        "Interval": label,
        "M1": m1_avg,
        "M1-1": m11_avg,
        "M1-2": m12_avg,
        "M1-C": m1c_avg,
        "M1-3": m13_avg,
        "M2": m2_avg,
        "M3-30": m3_30,
        "M3-15": m3_15,
        "M4-15": m4_15
    })

summary_df = pd.DataFrame(summary).round(2)

# =========================
# % DEVIATION
# =========================
dev_df = summary_df.copy()

methods = [
    "M1","M1-1","M1-2","M1-C",
    "M1-3","M3-30","M3-15","M4-15"
]

for m in methods:
    dev_df[m] = (
        (summary_df[m] - summary_df["M2"]) /
        summary_df["M2"]
    ) * 100

dev_df["M2"] = 0
dev_df = dev_df.round(2)

# =========================
# SAVE EXCEL
# =========================
with pd.ExcelWriter(
    "4a.final_sms_results_vehicle_sec_weighted.xlsx"
) as writer:

    summary_df.to_excel(writer, sheet_name="SMS_Results", index=False)
    dev_df.to_excel(writer, sheet_name="Percent_Deviation", index=False)

print("DONE — Road length printed ✅")

# =========================
# COMMON SETTINGS
# =========================
methods = summary_df.drop(columns=["Interval"]).columns
intervals = summary_df["Interval"]

n_methods = len(methods)
x = np.arange(len(intervals))
width = 0.8 / n_methods

colors = plt.cm.tab10(np.linspace(0, 1, n_methods))

# =========================
# BAR PLOT: SMS PER INTERVAL
# =========================
plt.figure(figsize=(12, 6))

for i, method in enumerate(methods):
    plt.bar(
        x + i * width,
        summary_df[method],
        width=width,
        color=colors[i],
        label=method
    )

for i, method in enumerate(methods):
    for j, val in enumerate(summary_df[method]):
        plt.text(
            x[j] + i * width,
            val,
            f"{val:.2f}",
            ha='center',
            va='bottom',
            fontsize=8
        )

plt.xticks(x + width * (n_methods - 1) / 2, intervals, rotation=45)
plt.ylabel("Space Mean Speed (km/h)")
plt.title("SMS Comparison Across Methods (Per Interval)\n"
          "Sathon-Convent Dec 04, 2025 1500-1530")

plt.legend(title="Methods", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig("4a.sms_interval_barplot.png", dpi=300)
plt.show()

# =========================
# BAR PLOT: % DEVIATION PER INTERVAL
# =========================
plt.figure(figsize=(12, 6))

for i, method in enumerate(methods):
    plt.bar(
        x + i * width,
        dev_df[method],
        width=width,
        color=colors[i],
        label=method
    )

for i, method in enumerate(methods):
    for j, val in enumerate(dev_df[method]):
        plt.text(
            x[j] + i * width,
            val,
            f"{val:.2f}%",
            ha='center',
            va='bottom',
            fontsize=8
        )

plt.xticks(x + width * (n_methods - 1) / 2, intervals, rotation=45)
plt.ylabel("% Deviation from M2")
plt.title("Method Bias Relative to M2 (Per Interval)")

plt.legend(title="Methods", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig("4a.dev_interval_barplot.png", dpi=300)
plt.show()
