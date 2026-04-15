import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import multiprocessing as mp
import os
import subprocess
import shutil
from functools import partial

# ---------------------------------------------------------
# 1. Global Data Loading (Shared across processes)
# ---------------------------------------------------------
print("Loading simulation data...")
csv_file = "simulation_output.csv"
data = pd.read_csv(csv_file, header=None, 
                   names=['t', 'x_s', 'y_s', 'z_s', 'x_m', 'y_m', 'z_m'])
time_days = data['t'] / 86400.0
total_frames = len(data)

dist_earth = np.sqrt(data['x_s']**2 + data['y_s']**2 + data['z_s']**2)
dist_moon = np.sqrt((data['x_s']-data['x_m'])**2 + (data['y_s']-data['y_m'])**2 + (data['z_s']-data['z_m'])**2)
max_dist = max(dist_earth.max(), dist_moon.max()) * 1.05

def get_camera_view(t, frame_idx):
    """Cinematic camera director for an isometric perspective"""
    cx, cy, cz = 0.0, 0.0, 0.0
    max_fov = 4.0e8  
    fov = max_fov
    phase = "Translunar Coast"

    if t < 1.5:
        fov = np.interp(t, [0.0, 1.5], [0.8e8, max_fov])
        phase = "High Earth Orbit & TLI Burn"
    elif 1.5 <= t < 4.0:
        fov = max_fov
        phase = "Outbound Translunar Coast"
    elif 4.0 <= t < 6.0:
        pan_weight = np.interp(t, [4.0, 4.5, 5.5, 6.0], [0.0, 0.7, 0.7, 0.0])
        cx = data['x_m'][frame_idx] * pan_weight
        cy = data['y_m'][frame_idx] * pan_weight
        cz = data['z_m'][frame_idx] * pan_weight
        fov = np.interp(t, [4.0, 4.5, 5.5, 6.0], [max_fov, 1.8e8, 1.8e8, max_fov])
        phase = "Lunar Gravity Assist"
    else: 
        phase = "Return Translunar Coast"
        if t >= 8.5:
            fov = np.interp(t, [8.5, 9.5, 10.0], [max_fov, max_fov, 1.5e8])
            phase = "Earth Return & Splashdown"
        else:
            fov = max_fov

    return cx, cy, cz, fov, phase

# ---------------------------------------------------------
# 2. Independent Frame Rendering Function
# ---------------------------------------------------------
def render_frame(frame, output_dir):
    """Renders a single dashboard frame and saves it to disk."""
    t_seconds = data['t'][frame]
    t = time_days[frame]
    
    plt.switch_backend('agg')
    plt.style.use('dark_background')
    
    # Slightly taller figure to accommodate the wide bottom row nicely
    fig = plt.figure(figsize=(12, 11))
    
    # New Layout: 
    # Row 0: 3D View (Col 0), XY Plane (Col 1), Engine Bar (Col 2)
    # Row 1: Distance Plot (Spans all columns)
    gs = gridspec.GridSpec(2, 3, width_ratios=[2.5, 1.2, 0.12], height_ratios=[2.2, 1])
    
    # Tightly pack the subplots to eliminate black borders
    fig.subplots_adjust(left=0.02, right=0.96, top=0.96, bottom=0.06, wspace=0.15, hspace=0.2)
    
    # =========================================================
    # VIEW 1: Main 3D Cinematic Window (Top Left)
    # =========================================================
    ax_3d = fig.add_subplot(gs[0, 0], projection='3d')
    ax_3d.grid(False)
    ax_3d.xaxis.pane.fill = False
    ax_3d.yaxis.pane.fill = False
    ax_3d.zaxis.pane.fill = False
    ax_3d.axis('off')

    ax_3d.set_title("Artemis II Mission Trajectory", color='gold', fontsize=22, pad=0)
    
    cx, cy, cz, fov, phase = get_camera_view(t, frame)
    ax_3d.text2D(0.02, 0.95, f"Mission Time: {t:.2f} Days", transform=ax_3d.transAxes, color='white', fontsize=14)
    ax_3d.text2D(0.02, 0.88, f"Phase: {phase}", transform=ax_3d.transAxes, color='cyan', fontsize=14)
    
    ax_3d.set_xlim([cx - fov, cx + fov])
    ax_3d.set_ylim([cy - fov, cy + fov])
    ax_3d.set_zlim([cz - fov, cz + fov])
    ax_3d.view_init(elev=30, azim=-45)

    # Plot Earth
    R_E = 6.371e6
    u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:30j]
    x_e = R_E * np.cos(u) * np.sin(v)
    y_e = R_E * np.sin(u) * np.sin(v)
    z_e = R_E * np.cos(v)
    ax_3d.plot_surface(x_e, y_e, z_e, color='dodgerblue', alpha=0.8, shade=True)

    start_idx = max(0, frame - 600)
    
    # Plot Moon
    ax_3d.plot(data['x_m'][start_idx:frame], data['y_m'][start_idx:frame], data['z_m'][start_idx:frame], color='dimgray', lw=1.5, linestyle=':')
    ax_3d.plot([data['x_m'][frame]], [data['y_m'][frame]], [data['z_m'][frame]], marker='o', color='lightgray', markersize=12)

    # Plot Spacecraft
    ax_3d.plot(data['x_s'][0:frame], data['y_s'][0:frame], data['z_s'][0:frame], color='cyan', lw=1.0, alpha=0.5)
    ax_3d.plot([data['x_s'][frame]], [data['y_s'][frame]], [data['z_s'][frame]], marker='D', color='gray', markersize=7)

    # =========================================================
    # VIEW 2: 2D Tactical X-Y Plane (Top Middle)
    # =========================================================
    ax_xy = fig.add_subplot(gs[0, 1])
    ax_xy.set_title("ECI X-Y Plane", color='gold', fontsize=13)
    ax_xy.set_facecolor('#0a0a0a')
    ax_xy.set_aspect('equal')
    ax_xy.axis('off')
    
    ax_xy.set_xlim([-4.2e8, 4.2e8])
    ax_xy.set_ylim([-4.2e8, 4.2e8])
    
    ax_xy.plot(data['x_m'][:total_frames], data['y_m'][:total_frames], color='dimgray', lw=0.8, alpha=0.3)
    ax_xy.plot(data['x_s'][:total_frames], data['y_s'][:total_frames], color='cyan', lw=0.8, alpha=0.3)
    
    earth_circle = plt.Circle((0, 0), R_E * 2.5, color='dodgerblue', alpha=0.8) 
    ax_xy.add_patch(earth_circle)
    
    ax_xy.plot(data['x_m'][start_idx:frame], data['y_m'][start_idx:frame], color='lightgray', lw=1.2)
    ax_xy.plot([data['x_m'][frame]], [data['y_m'][frame]], marker='o', color='lightgray', markersize=6)
    
    ax_xy.plot(data['x_s'][0:frame], data['y_s'][0:frame], color='cyan', lw=1.0, alpha=0.7)
    ax_xy.plot([data['x_s'][frame]], [data['y_s'][frame]], marker='D', color='gray', markersize=5)

    # =========================================================
    # VIEW 3: Engine Burn Telemetry (Top Right)
    # =========================================================
    ax_engine = fig.add_subplot(gs[0, 2])
    ax_engine.axis('off')
    
    burns = [
        {"name": "TLI BURN", "start": 86400.0, "end": 86720.0},
        {"name": "OTC-1 BURN", "start": 250000.0, "end": 250120.0}, 
        {"name": "RTC-3 BURN", "start": 780000.0, "end": 780120.0}  
    ]
    
    is_burning = False
    active_burn = ""
    for b in burns:
        if b["start"] <= t_seconds <= b["end"]:
            is_burning = True
            active_burn = b["name"]
            break

    if is_burning:
        bar_color = '#ff3300' 
        bar_text = f"ENGINE\nACTIVE\n\n[{active_burn}]"
        text_color = 'white'
    else:
        bar_color = '#1a1a1a' 
        bar_text = "ENGINE\nIDLE"
        text_color = 'gray'

    rect = patches.Rectangle((0, 0), 1, 1, facecolor=bar_color, edgecolor='dimgray', lw=2)
    ax_engine.add_patch(rect)
    
    ax_engine.text(0.5, 0.5, bar_text, color=text_color, fontsize=12, 
                   ha='center', va='center', rotation=90, fontweight='bold')
    
    ax_engine.set_xlim([0, 1])
    ax_engine.set_ylim([0, 1])

    # =========================================================
    # VIEW 4: Distance Diagnostics (Bottom Row, Spans All Cols)
    # =========================================================
    ax_dist = fig.add_subplot(gs[1, :])
    ax_dist.set_title("Spacecraft Distance Telemetry", color='gold', fontsize=13)
    ax_dist.set_facecolor('#0a0a0a')
    
    ax_dist.set_xlim([0, time_days.iloc[-1]])
    ax_dist.set_ylim([0, max_dist])
    ax_dist.set_xlabel("Time [Days]", color='gray', fontsize=10)
    ax_dist.set_ylabel("Distance [m]", color='gray', fontsize=10)
    ax_dist.tick_params(colors='gray', labelsize=9)
    ax_dist.grid(color='gray', linestyle=':', alpha=0.3)
    
    ax_dist.plot(time_days, dist_earth, color='dodgerblue', alpha=0.2, lw=1.5)
    ax_dist.plot(time_days, dist_moon, color='hotpink', alpha=0.2, lw=1.5)
    
    ax_dist.plot(time_days[:frame], dist_earth[:frame], color='dodgerblue', lw=2.0, label="To Earth")
    ax_dist.plot(time_days[:frame], dist_moon[:frame], color='hotpink', lw=2.0, label="To Moon")
    
    ax_dist.plot([t], [dist_earth[frame]], marker='o', color='dodgerblue', markersize=5)
    ax_dist.plot([t], [dist_moon[frame]], marker='o', color='hotpink', markersize=5)
    
    ax_dist.axvline(x=t, color='white', linestyle='--', alpha=0.5, lw=1)
    ax_dist.legend(loc='upper right', fontsize=10, facecolor='#0a0a0a', edgecolor='gray')

    # =========================================================
    # Save & Cleanup
    # =========================================================
    filepath = os.path.join(output_dir, f"frame_{frame:04d}.png")
    fig.savefig(filepath, dpi=150, facecolor='#0a0a0a', bbox_inches='tight')
    plt.close(fig)
    
    if frame % 50 == 0:
        print(f"Rendered frame {frame}/{total_frames}")

# ---------------------------------------------------------
# 3. Main Parallel Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    frames_dir = "temp_frames"
    output_video = "out/artemis_dashboard_final.mp4"
    
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)

    print(f"Starting parallel render of {total_frames} frames...")
    print(f"Utilizing {mp.cpu_count()} CPU cores.")

    frames = range(total_frames)
    render_func = partial(render_frame, output_dir=frames_dir)
    
    with mp.Pool(processes=mp.cpu_count()) as pool:
        pool.map(render_func, frames)

    print("\nAll frames rendered! Stitching with FFmpeg...")

    ffmpeg_cmd = [
        "ffmpeg", "-y", 
        "-framerate", "30", 
        "-i", f"{frames_dir}/frame_%04d.png", 
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", 
        "-pix_fmt", "yuv420p", 
        output_video
    ]
    
    try:
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
        print(f"\nSuccess! High-resolution dashboard video saved as: {output_video}")
    except Exception as e:
        print(f"\nError running FFmpeg: {e}")