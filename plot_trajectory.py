"""
Artemis II Trajectory Visualization
Reads simulation_output.csv and plots spacecraft + Moon trajectories.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import sys

try:
    import yaml
except ImportError:
    yaml = None

# ──────────────────────────────────────────────
# Load Data
# ──────────────────────────────────────────────
filename = sys.argv[1] if len(sys.argv) > 1 else "simulation_output.csv"
data = np.loadtxt(filename, delimiter=",")

t      = data[:, 0]           # time [s]
sc_x   = data[:, 1] / 1e3    # spacecraft x [km]
sc_y   = data[:, 2] / 1e3    # spacecraft y [km]
sc_z   = data[:, 3] / 1e3    # spacecraft z [km]
m_x    = data[:, 4] / 1e3    # moon x [km]
m_y    = data[:, 5] / 1e3    # moon y [km]
m_z    = data[:, 6] / 1e3    # moon z [km]

t_days = t / 86400.0

# Burn schedule (from config) for plot annotations
burn_times_days = []
burn_names = []
config_file = sys.argv[2] if len(sys.argv) > 2 else "config.yaml"
if yaml is not None:
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        burns = cfg.get("burn_schedule", [])
        if isinstance(burns, dict):
            burns = [burns]
        for burn in burns:
            if not isinstance(burn, dict):
                continue
            t_start = burn.get("start_time_s", None)
            if t_start is None:
                continue
            burn_times_days.append(float(t_start) / 86400.0)
            burn_names.append(str(burn.get("name", "Burn")))
    except Exception as e:
        print(f"Warning: could not read burn schedule from {config_file}: {e}")
else:
    print("Warning: PyYAML is not installed, burn times will not be shown.")

# Distances
dist_earth = np.sqrt(sc_x**2 + sc_y**2 + sc_z**2)
dist_moon  = np.sqrt((sc_x - m_x)**2 + (sc_y - m_y)**2 + (sc_z - m_z)**2)
idx_closest = np.argmin(dist_moon)
sc_speed   = np.zeros_like(t)
if data.shape[1] > 7:
    # If velocity columns exist
    sc_speed = np.sqrt(data[:, 4]**2 + data[:, 5]**2 + data[:, 6]**2)

R_E = 6371.0   # km
R_M = 1737.4   # km

# ──────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────
plt.style.use("dark_background")
COLORS = {
    "bg":         "#0a0e17",
    "earth":      "#2d6a9f",
    "moon":       "#b0b0b0",
    "sc_start":   "#00e5ff",
    "sc_end":     "#ff3d71",
    "moon_orbit": "#444444",
    "grid":       "#1a1f2e",
    "text":       "#c8d0e0",
    "accent":     "#ffd866",
}

def make_gradient_line(ax, x, y, cmap_name="cool", lw=1.2, alpha=0.9):
    """Draw a line colored by trajectory progress."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0, len(x))
    lc = LineCollection(segments, cmap=cmap_name, norm=norm, linewidths=lw, alpha=alpha)
    lc.set_array(np.arange(len(x)))
    ax.add_collection(lc)
    return lc

# ──────────────────────────────────────────────
# Figure 1: Full Trajectory (x-y plane)
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 10), facecolor=COLORS["bg"])
ax.set_facecolor(COLORS["bg"])

# Moon orbit trace
ax.plot(m_x, m_y, color=COLORS["moon_orbit"], lw=0.5, alpha=0.4, label="Moon orbit")

# Spacecraft trajectory (gradient colored by time)
lc = make_gradient_line(ax, sc_x, sc_y, cmap_name="cool", lw=1.5)
cbar = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.02)
cbar.set_label("Time progression", color=COLORS["text"], fontsize=10)
cbar.ax.tick_params(colors=COLORS["text"], labelsize=8)

# Moon position (start and end)
ax.plot(m_x[0], m_y[0], "o", color=COLORS["moon"], ms=8, zorder=5)
ax.annotate("Moon (t=0)", (m_x[0], m_y[0]), textcoords="offset points",
            xytext=(12, 8), color=COLORS["moon"], fontsize=8)
ax.plot(m_x[-1], m_y[-1], "o", color=COLORS["moon"], ms=8, alpha=0.7, zorder=5)
ax.annotate("Moon (t=end)", (m_x[-1], m_y[-1]), textcoords="offset points",
            xytext=(12, -12), color=COLORS["moon"], fontsize=8, alpha=0.6)
ax.plot(m_x[idx_closest], m_y[idx_closest], "o", color=COLORS["moon"], ms=9,
    mec=COLORS["accent"], mew=1.0, zorder=6)
ax.annotate("Moon @ closest approach", (m_x[idx_closest], m_y[idx_closest]),
        textcoords="offset points", xytext=(14, 14),
        color=COLORS["accent"], fontsize=8, fontweight="bold")

# Start / end markers for spacecraft
ax.plot(sc_x[0], sc_y[0], "*", color=COLORS["sc_start"], ms=12, zorder=15, label="TLI")
ax.plot(sc_x[-1], sc_y[-1], "D", color=COLORS["sc_end"], ms=8, zorder=15, label="Reentry")
ax.plot(sc_x[idx_closest], sc_y[idx_closest], "o", color=COLORS["sc_start"], ms=4,
    mec=COLORS["accent"], mew=0.8, zorder=16)
ax.annotate("Orion @ closest approach", (sc_x[idx_closest], sc_y[idx_closest]),
        textcoords="offset points", xytext=(10, -12),
        color=COLORS["sc_start"], fontsize=8)

# Physical-scale body disks
earth = Circle((0, 0), R_E, color=COLORS["earth"], alpha=0.6, zorder=10)
moon = Circle((m_x[idx_closest], m_y[idx_closest]), R_M, color=COLORS["moon"], alpha=0.75, zorder=6)
ax.add_patch(earth)
ax.add_patch(moon)
ax.annotate("Earth", (0, 0), textcoords="offset points",
            xytext=(15, 15), color=COLORS["earth"], fontsize=10, fontweight="bold")
ax.annotate("Moon", (m_x[idx_closest], m_y[idx_closest]), textcoords="offset points",
            xytext=(12, -18), color=COLORS["moon"], fontsize=9, fontweight="bold")

ax.set_xlabel("x  [km]", color=COLORS["text"], fontsize=11)
ax.set_ylabel("y  [km]", color=COLORS["text"], fontsize=11)
ax.set_title("Artemis II Trajectory — ECI x-y Plane", color=COLORS["accent"],
             fontsize=14, fontweight="bold", pad=15)
ax.set_aspect("equal")
ax.legend(loc="upper left", fontsize=9, framealpha=0.3)
ax.tick_params(colors=COLORS["text"])
ax.grid(True, color=COLORS["grid"], alpha=0.3, lw=0.5)

fig.tight_layout()
fig.savefig("out/trajectory_xy.png", dpi=180, facecolor=COLORS["bg"])
print("Saved: trajectory_xy.png")

# ──────────────────────────────────────────────
# Figure 2: x-z plane (shows inclination)
# ──────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 10), facecolor=COLORS["bg"])
ax2.set_facecolor(COLORS["bg"])

make_gradient_line(ax2, sc_x, sc_z, cmap_name="cool", lw=1.5)
ax2.plot(m_x, m_z, color=COLORS["moon_orbit"], lw=0.5, alpha=0.4)
ax2.plot(m_x[idx_closest], m_z[idx_closest], "o", color=COLORS["moon"], ms=9,
         mec=COLORS["accent"], mew=1.0, zorder=16)
ax2.annotate("Moon @ closest approach", (m_x[idx_closest], m_z[idx_closest]),
             textcoords="offset points", xytext=(14, 14),
             color=COLORS["accent"], fontsize=8, fontweight="bold")

earth2 = Circle((0, 0), R_E, color=COLORS["earth"], alpha=0.6, zorder=10)
moon2 = Circle((m_x[idx_closest], m_z[idx_closest]), R_M, color=COLORS["moon"], alpha=0.75, zorder=6)
ax2.add_patch(earth2)
ax2.add_patch(moon2)
ax2.annotate("Earth", (0, 0), textcoords="offset points",
             xytext=(15, 15), color=COLORS["earth"], fontsize=10, fontweight="bold")
ax2.annotate("Moon", (m_x[idx_closest], m_z[idx_closest]), textcoords="offset points",
             xytext=(12, -18), color=COLORS["moon"], fontsize=9, fontweight="bold")
ax2.plot(sc_x[0], sc_z[0], "*", color=COLORS["sc_start"], ms=12, zorder=15)
ax2.plot(sc_x[-1], sc_z[-1], "D", color=COLORS["sc_end"], ms=8, zorder=15)
ax2.plot(sc_x[idx_closest], sc_z[idx_closest], "o", color=COLORS["sc_start"], ms=4,
         mec=COLORS["accent"], mew=0.8, zorder=16)

ax2.set_xlabel("x  [km]", color=COLORS["text"], fontsize=11)
ax2.set_ylabel("z  [km]", color=COLORS["text"], fontsize=11)
ax2.set_title("Artemis II Trajectory — ECI x-z Plane (inclination view)",
              color=COLORS["accent"], fontsize=14, fontweight="bold", pad=15)
ax2.set_aspect("equal")
ax2.tick_params(colors=COLORS["text"])
ax2.grid(True, color=COLORS["grid"], alpha=0.3, lw=0.5)

fig2.tight_layout()
fig2.savefig("out/trajectory_xz.png", dpi=180, facecolor=COLORS["bg"])
print("Saved: trajectory_xz.png")

# ──────────────────────────────────────────────
# Figure 3: Distance & Diagnostics over time
# ──────────────────────────────────────────────
fig3, axes = plt.subplots(2, 1, figsize=(14, 8), facecolor=COLORS["bg"], sharex=True)

# Distance to Earth
axes[0].set_facecolor(COLORS["bg"])
axes[0].plot(t_days, dist_earth, color=COLORS["sc_start"], lw=1.2, label="Distance to Earth")
axes[0].axhline(384400, color=COLORS["moon"], ls="--", lw=0.7, alpha=0.5, label="Moon orbit radius")
for i, burn_day in enumerate(burn_times_days):
    axes[0].axvline(
        burn_day,
        color=COLORS["accent"],
        ls=":",
        lw=0.9,
        alpha=0.65,
        label="Engine burn" if i == 0 else None,
    )
axes[0].set_ylabel("Distance to Earth  [km]", color=COLORS["text"], fontsize=10)
axes[0].legend(fontsize=9, framealpha=0.3)
axes[0].tick_params(colors=COLORS["text"])
axes[0].grid(True, color=COLORS["grid"], alpha=0.3, lw=0.5)
axes[0].set_title("Artemis II — Distance Diagnostics", color=COLORS["accent"],
                   fontsize=13, fontweight="bold", pad=10)

# Distance to Moon
axes[1].set_facecolor(COLORS["bg"])
axes[1].plot(t_days, dist_moon, color=COLORS["sc_end"], lw=1.2, label="Distance to Moon")
axes[1].axhline(6513 + R_M, color=COLORS["accent"], ls="--", lw=0.7, alpha=0.5,
                label=f"Expected closest approach ({6513 + R_M:.0f} km)")
for burn_day, burn_name in zip(burn_times_days, burn_names):
    axes[1].axvline(burn_day, color=COLORS["accent"], ls=":", lw=0.9, alpha=0.65)
    axes[1].text(
        burn_day,
        0.98,
        burn_name,
        transform=axes[1].get_xaxis_transform(),
        rotation=90,
        va="top",
        ha="left",
        color=COLORS["accent"],
        fontsize=7,
        alpha=0.85,
    )
axes[1].set_ylabel("Distance to Moon  [km]", color=COLORS["text"], fontsize=10)
axes[1].set_xlabel("Time  [days]", color=COLORS["text"], fontsize=10)
axes[1].legend(fontsize=9, framealpha=0.3)
axes[1].tick_params(colors=COLORS["text"])
axes[1].grid(True, color=COLORS["grid"], alpha=0.3, lw=0.5)

fig3.tight_layout()
fig3.savefig("out/distances.png", dpi=180, facecolor=COLORS["bg"])
print("Saved: distances.png")

# ──────────────────────────────────────────────
# Figure 4: 3D trajectory
# ──────────────────────────────────────────────
fig4 = plt.figure(figsize=(12, 10), facecolor=COLORS["bg"])
ax3d = fig4.add_subplot(111, projection="3d", facecolor=COLORS["bg"])

# Spacecraft
ax3d.plot(sc_x, sc_y, sc_z, color=COLORS["sc_start"], lw=0.8, alpha=0.9, label="Orion")
# Moon
ax3d.plot(m_x, m_y, m_z, color=COLORS["moon"], lw=0.5, alpha=0.4, label="Moon")
ax3d.scatter([m_x[0]], [m_y[0]], [m_z[0]], color=COLORS["moon"], s=48,
             marker="o", zorder=15, label="Moon (t=0)")
ax3d.scatter([m_x[-1]], [m_y[-1]], [m_z[-1]], color=COLORS["moon"], s=48,
             marker="o", alpha=0.75, zorder=15, label="Moon (t=end)")
ax3d.scatter([m_x[idx_closest]], [m_y[idx_closest]], [m_z[idx_closest]],
             color=COLORS["moon"], s=58, marker="o", edgecolors=COLORS["accent"],
             linewidths=1.0, zorder=15,
             label="Moon @ closest approach")
# Earth
earth_scale = 100.0
moon_scale = earth_scale * (R_M / R_E) ** 2
ax3d.scatter([0], [0], [0], color=COLORS["earth"], s=earth_scale, zorder=10, label="Earth")
ax3d.scatter([m_x[idx_closest]], [m_y[idx_closest]], [m_z[idx_closest]],
             color=COLORS["moon"], s=moon_scale, zorder=10)
# Start / end
ax3d.scatter([sc_x[0]], [sc_y[0]], [sc_z[0]], color=COLORS["sc_start"], s=60, marker="*", zorder=15)
ax3d.scatter([sc_x[-1]], [sc_y[-1]], [sc_z[-1]], color=COLORS["sc_end"], s=40, marker="D", zorder=15)
ax3d.scatter([sc_x[idx_closest]], [sc_y[idx_closest]], [sc_z[idx_closest]],
             color=COLORS["sc_start"], s=20, marker="o", edgecolors=COLORS["accent"],
             linewidths=0.8, zorder=16, label="Orion @ closest approach")

ax3d.set_xlabel("x [km]", color=COLORS["text"], fontsize=9, labelpad=10)
ax3d.set_ylabel("y [km]", color=COLORS["text"], fontsize=9, labelpad=10)
ax3d.set_zlabel("z [km]", color=COLORS["text"], fontsize=9, labelpad=10)
ax3d.set_title("Artemis II — 3D Trajectory", color=COLORS["accent"],
               fontsize=14, fontweight="bold", pad=15)
ax3d.tick_params(colors=COLORS["text"], labelsize=7)
ax3d.legend(fontsize=9, framealpha=0.3)

# Pane colors
ax3d.xaxis.pane.set_facecolor(COLORS["bg"])
ax3d.yaxis.pane.set_facecolor(COLORS["bg"])
ax3d.zaxis.pane.set_facecolor(COLORS["bg"])
ax3d.xaxis.pane.set_edgecolor(COLORS["grid"])
ax3d.yaxis.pane.set_edgecolor(COLORS["grid"])
ax3d.zaxis.pane.set_edgecolor(COLORS["grid"])

fig4.tight_layout()
fig4.savefig("out/trajectory_3d.png", dpi=180, facecolor=COLORS["bg"])
print("Saved: trajectory_3d.png")

# ──────────────────────────────────────────────
# Summary Stats
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ARTEMIS II SIMULATION SUMMARY")
print("=" * 55)
print(f"  Simulation duration:        {t_days[-1]:.2f} days")
print(f"  Max distance from Earth:    {dist_earth.max():.0f} km")
print(f"  Min distance to Moon:       {dist_moon.min():.0f} km")
print(f"  Min distance to Moon surface: {dist_moon.min() - R_M:.0f} km")
print(f"  Expected closest approach:  6,513 km (above surface)")
print(f"  Expected max Earth dist:    ~400,171 km")
print("=" * 55)

print(f"\n  Closest lunar approach at t = {t_days[idx_closest]:.2f} days")
print(f"  Spacecraft position at closest approach:")
print(f"    x = {sc_x[idx_closest]:.0f} km")
print(f"    y = {sc_y[idx_closest]:.0f} km")
print(f"    z = {sc_z[idx_closest]:.0f} km")
print(f"  Moon position at closest approach:")
print(f"    x = {m_x[idx_closest]:.0f} km")
print(f"    y = {m_y[idx_closest]:.0f} km")
print(f"    z = {m_z[idx_closest]:.0f} km")

# plt.show()