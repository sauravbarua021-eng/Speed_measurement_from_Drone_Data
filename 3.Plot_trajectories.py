import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Load data
# =========================
file_path = "3.trajectory_1s_final.xlsx"
df = pd.read_excel(file_path)

# Ensure proper sorting
df = df.sort_values(by=["Track ID", "Time [s]"])

# =========================
# Create plot
# =========================
fig, ax = plt.subplots(figsize=(10, 6))

# Plot each vehicle trajectory
for track_id, group in df.groupby("Track ID"):
    ax.plot(group["Time [s]"], group["cumulative_distance"], linewidth=1)

# =========================
# Labels
# =========================
ax.set_xlabel("Time [s]")
ax.set_ylabel("Space [m]")

# =========================
# Title + Subtitle
# =========================
ax.set_title(
    "Space-Time Trajectories of Vehicle\n"
    "Location: Sathon-Convent, Approach: Sathon Road (All lanes combined)\n"
    "Dec 04, 2026 1500-1530",
    fontsize=14,
    fontweight='bold'
)

# =========================
# Grid
# =========================
ax.grid(True, linestyle='--', alpha=0.6)

# =========================
# Layout adjustment
# =========================
plt.tight_layout()

# =========================
# Save plot
# =========================
plt.savefig("3a.trajectory_plots.png", dpi=300)

# =========================
# Show plot
# =========================
plt.show()