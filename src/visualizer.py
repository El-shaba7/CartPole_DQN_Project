import math
import numpy as np
import torch
import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image as PILImage, ImageDraw, ImageFont
import imageio

from src.trainer import PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _apply_publication_style():
    """Configure Matplotlib rcParams for clean, publication-grade scientific figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.92,
    })


def _load_font(size: int, bold: bool = False):
    """Load a crisp TrueType font on Windows/Linux with safe fallback."""
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for fname in candidates:
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            continue
    return ImageFont.load_default()


def plot_training_progress(history: dict, save_path=OUTPUT_DIR / "stage4_learning_curves.png") -> None:
    """
    Generate a publication-grade 3-panel GridSpec figure capturing:
      - Panel A (Top, Wide): Episode Rewards + Rolling Mean ± 1 SD Band + Epsilon Overlay
      - Panel B (Bottom Left): Greedy Validation Trajectory (epsilon=0.0) with Solved Milestones
      - Panel C (Bottom Right): Bellman TD Error Convergence
    """
    _apply_publication_style()

    rewards = np.array(history["training_rewards"], dtype=np.float32)
    val_episodes, val_scores = zip(*history["validation_rewards"])
    losses = np.array(history["losses"], dtype=np.float32)
    epsilons = np.array(history.get("epsilons", []), dtype=np.float32)
    episodes = np.arange(len(rewards))

    fig = plt.figure(figsize=(15, 9.5), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.22)

    # PANEL A: Training Dynamics (Mean ± SD Confidence Band + Epsilon Decay)
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.plot(episodes, rewards, color="#90CAF9", alpha=0.45, linewidth=1.0, label="Raw Episode Reward")

    window = 25
    if len(rewards) >= window:
        rolling_mean = np.convolve(rewards, np.ones(window) / window, mode="valid")
        rolling_std = np.array([np.std(rewards[i - window + 1 : i + 1]) for i in range(window - 1, len(rewards))])
        x_roll = episodes[window - 1 :]

        ax_main.plot(x_roll, rolling_mean, color="#1565C0", linewidth=2.5, label=f"Rolling Mean ({window}-ep window)")
        ax_main.fill_between(
            x_roll,
            np.clip(rolling_mean - rolling_std, 0, 500),
            np.clip(rolling_mean + rolling_std, 0, 500),
            color="#1565C0",
            alpha=0.16,
            label="±1 SD Variance Band",
        )

    ax_main.axhline(195, color="#F57C00", linestyle="--", linewidth=1.3, label="Classic Solved Threshold (195)")
    ax_main.axhline(475, color="#2E7D32", linestyle=":", linewidth=1.6, label="Gymnasium v1 Threshold (475)")

    ax_main.set_title("A. Learning Dynamics: Cumulative Reward Progression & Exploration Decay", fontsize=13, fontweight="bold", loc="left", pad=10)
    ax_main.set_xlabel("Training Episode", fontsize=11)
    ax_main.set_ylabel("Episode Return (Steps Survived)", fontsize=11, color="#1565C0")
    ax_main.set_ylim(-10, 535)

    if len(epsilons) == len(rewards):
        ax_eps = ax_main.twinx()
        ax_eps.spines["top"].set_visible(False)
        ax_eps.grid(False)
        ax_eps.plot(episodes, epsilons, color="#D84315", linestyle="-.", linewidth=1.8, alpha=0.8, label="Exploration Rate (ε)")
        ax_eps.set_ylabel("Exploration Probability (ε)", fontsize=11, color="#D84315")
        ax_eps.set_ylim(-0.05, 1.08)

        lines1, labels1 = ax_main.get_legend_handles_labels()
        lines2, labels2 = ax_eps.get_legend_handles_labels()
        ax_main.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=9.5)
    else:
        ax_main.legend(loc="upper left", ncol=2, fontsize=9.5)

    # PANEL B: Pure Exploitation Validation Curve (epsilon = 0.0)
    ax_val = fig.add_subplot(gs[1, 0])
    ax_val.plot(val_episodes, val_scores, "o-", color="#00897B", linewidth=2.3, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, label="Greedy Policy (ε = 0.0)")
    ax_val.fill_between(val_episodes, 0, val_scores, color="#00897B", alpha=0.10)
    ax_val.axhline(195, color="#F57C00", linestyle="--", linewidth=1.2, label="Solved Threshold (195)")
    ax_val.axhline(500, color="#1B5E20", linestyle=":", linewidth=1.5, label="Theoretical Ceiling (500)")

    for ep, sc in zip(val_episodes, val_scores):
        if sc >= 500.0:
            ax_val.annotate(
                f"First check at 500\n(Ep {ep})",
                xy=(ep, sc),
                xytext=(max(10, ep - 130), 390),
                arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.4),
                fontsize=9.5,
                fontweight="bold",
                color="#1B5E20",
                bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec="#2E7D32", lw=0.8),
            )
            break

    ax_val.set_title("B. Greedy Validation Trajectory (No Exploration Noise)", fontsize=12, fontweight="bold", loc="left", pad=8)
    ax_val.set_xlabel("Training Episode", fontsize=11)
    ax_val.set_ylabel("Mean Validation Return", fontsize=11)
    ax_val.set_ylim(0, 545)
    ax_val.legend(loc="lower right", fontsize=9.5)

    # PANEL C: Bellman TD Error (Dopaminergic Prediction Error Proxy)
    ax_loss = fig.add_subplot(gs[1, 1])
    # Episodes before the buffer holds one batch have no loss; use the recorded episode index when available
    loss_ep = np.array(history.get("loss_episodes") or (np.arange(len(losses)) + (len(rewards) - len(losses))))
    ax_loss.plot(loss_ep, losses, color="#8E24AA", alpha=0.35, linewidth=1.0, label="Episode Mean TD Loss")
    if len(losses) >= 15:
        smooth_loss = np.convolve(losses, np.ones(15) / 15, mode="valid")
        ax_loss.plot(loss_ep[14:], smooth_loss, color="#6A1B9A", linewidth=2.3, label="Smoothed TD Loss (15-ep)")

    ax_loss.set_title("C. Bellman Temporal-Difference (TD) Loss", fontsize=12, fontweight="bold", loc="left", pad=8)
    ax_loss.set_xlabel("Training Episode", fontsize=11)
    ax_loss.set_ylabel("Mean Squared TD Error (MSE)", fontsize=11)
    ax_loss.legend(loc="upper right", fontsize=9.5)

    fig.suptitle("Deep Q-Network (DQN) Training & Cognitive Learning Dynamics on CartPole-v1", fontsize=15, fontweight="bold", y=0.98)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"📊 Publication-grade learning curves saved to: {save_path}")


def visualize_policy(
    q_network: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
    save_path=OUTPUT_DIR / "stage4_policy_heatmap.png",
) -> None:
    """
    Generate a 3-panel State-Space & Phase-Portrait Policy Landscape:
      - Panel A: Discrete Action Boundary across Position (x) vs. Angle (theta)
      - Panel B: Continuous Action-Value Advantage Q(Right) - Q(Left) with Iso-Contours
      - Panel C: Angular Phase Portrait (Pole Angle theta vs. Angular Velocity theta_dot)
    """
    _apply_publication_style()
    q_network.eval()

    res = 80
    positions = np.linspace(-2.4, 2.4, res)
    angles = np.linspace(-0.21, 0.21, res)
    ang_vels = np.linspace(-2.5, 2.5, res)

    policy_pos_ang = np.zeros((res, res))
    adv_pos_ang = np.zeros((res, res))
    adv_phase = np.zeros((res, res))

    for i, pos in enumerate(positions):
        batch_states = np.column_stack([
            np.full(res, pos),
            np.zeros(res),
            angles,
            np.zeros(res),
        ]).astype(np.float32)
        with torch.no_grad():
            q_vals = q_network(torch.FloatTensor(batch_states).to(device)).cpu().numpy()
        policy_pos_ang[i, :] = np.argmax(q_vals, axis=1)
        adv_pos_ang[i, :] = q_vals[:, 1] - q_vals[:, 0]

    for i, ang in enumerate(angles):
        batch_states = np.column_stack([
            np.zeros(res),
            np.zeros(res),
            np.full(res, ang),
            ang_vels,
        ]).astype(np.float32)
        with torch.no_grad():
            q_vals = q_network(torch.FloatTensor(batch_states).to(device)).cpu().numpy()
        adv_phase[i, :] = q_vals[:, 1] - q_vals[:, 0]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=300)

    # Panel A: Crisp Binary Decision Boundary
    discrete_cmap = matplotlib.colormaps["coolwarm"].resampled(2)
    im0 = axes[0].imshow(
        policy_pos_ang.T,
        origin="lower",
        cmap=discrete_cmap,
        extent=[-2.4, 2.4, -0.21, 0.21],
        aspect="auto",
    )
    axes[0].axvline(0, color="black", linestyle="--", alpha=0.45, linewidth=1)
    axes[0].axhline(0, color="black", linestyle="--", alpha=0.45, linewidth=1)
    cbar0 = plt.colorbar(im0, ax=axes[0], ticks=[0.25, 0.75], fraction=0.046, pad=0.04)
    cbar0.ax.set_yticklabels(["0: Push Left", "1: Push Right"], fontsize=9.5)
    axes[0].set_title("A. Discrete Policy Decision Map\n(x vs. θ | v = 0, ω = 0)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Cart Position x (m)", fontsize=10.5)
    axes[0].set_ylabel("Pole Angle θ (rad)", fontsize=10.5)

    # Panel B: Continuous Q-Advantage + Decision Contours
    vmax1 = np.max(np.abs(adv_pos_ang))
    im1 = axes[1].imshow(
        adv_pos_ang.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax1,
        vmax=vmax1,
        extent=[-2.4, 2.4, -0.21, 0.21],
        aspect="auto",
    )
    X1, Y1 = np.meshgrid(positions, angles)
    axes[1].contour(X1, Y1, adv_pos_ang.T, levels=[0.0], colors="black", linewidths=2.0, linestyles="-")
    plt.colorbar(im1, ax=axes[1], label="Q(Right) − Q(Left)", fraction=0.046, pad=0.04)
    axes[1].set_title("B. Value Advantage & Zero-Boundary\n(Black Contour: Q_Right = Q_Left)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Cart Position x (m)", fontsize=10.5)
    axes[1].set_ylabel("Pole Angle θ (rad)", fontsize=10.5)

    # Panel C: Phase Portrait (Angle vs. Angular Velocity)
    vmax2 = np.max(np.abs(adv_phase))
    im2 = axes[2].imshow(
        adv_phase.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax2,
        vmax=vmax2,
        extent=[-0.21, 0.21, -2.5, 2.5],
        aspect="auto",
    )
    X2, Y2 = np.meshgrid(angles, ang_vels)
    axes[2].contour(X2, Y2, adv_phase.T, levels=[0.0], colors="black", linewidths=2.0)
    axes[2].axvline(0, color="black", linestyle="--", alpha=0.4, linewidth=1)
    axes[2].axhline(0, color="black", linestyle="--", alpha=0.4, linewidth=1)
    plt.colorbar(im2, ax=axes[2], label="Q(Right) − Q(Left)", fraction=0.046, pad=0.04)
    axes[2].set_title("C. Angular Phase-Space Policy\n(θ vs. ω | x = 0, v = 0)", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Pole Angle θ (rad)", fontsize=10.5)
    axes[2].set_ylabel("Pole Angular Velocity ω (rad/s)", fontsize=10.5)

    fig.suptitle("Learned Neural Policy Geometry & Value Landscapes Across State Space", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"🗺️ Publication-grade policy landscape saved to: {save_path}")


def record_agent_gif(
    q_network: torch.nn.Module,
    gif_path=OUTPUT_DIR / "cartpole_trained_agent.gif",
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> float:
    """
    Custom High-Definition 2D Physics Renderer (2x Supersampled Antialiasing):
    Renders a sleek lab-grade CartPole with rotating spoked wheels, force thrusters,
    metallic pole with pivot bearing, track danger zones, and a live Q-value HUD.
    """
    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=seed)
    frames = []
    total_reward = 0.0
    terminated = truncated = False

    W, H = 1600, 900
    OUT_W, OUT_H = 800, 450

    font_title = _load_font(34, bold=True)
    font_med = _load_font(26, bold=True)
    font_sm = _load_font(22, bold=False)

    track_y = 650
    track_left, track_right = 140, W - 140
    track_width = track_right - track_left
    world_limit = 2.4

    def x_to_px(x_val: float) -> float:
        return track_left + ((x_val + world_limit) / (2.0 * world_limit)) * track_width

    q_network.eval()
    step = 0

    while not (terminated or truncated):
        with torch.no_grad():
            q_vals = q_network(torch.FloatTensor(state).unsqueeze(0).to(device)).cpu().numpy()[0]
        action = int(np.argmax(q_vals))

        if step % 2 == 0:
            x, x_dot, theta, theta_dot = state
            img = PILImage.new("RGB", (W, H), (15, 23, 42))  # Dark Lab Background
            draw = ImageDraw.Draw(img)

            # 1. Subtle Coordinate Grid
            for gx in range(0, W, 80):
                draw.line([(gx, 0), (gx, H)], fill=(26, 36, 56), width=1)
            for gy in range(0, H, 80):
                draw.line([(0, gy), (W, gy)], fill=(26, 36, 56), width=1)

            # 2. Track Rail, Danger Zones & Ruler Ticks
            draw.rectangle([(track_left - 40, track_y - 8), (track_left + 30, track_y + 8)], fill=(220, 38, 38))
            draw.rectangle([(track_right - 30, track_y - 8), (track_right + 40, track_y + 8)], fill=(220, 38, 38))
            draw.rectangle([(track_left, track_y - 6), (track_right, track_y + 6)], fill=(100, 116, 139))
            draw.line([(track_left, track_y - 4), (track_right, track_y - 4)], fill=(148, 163, 184), width=2)

            for tick in [-2.4, -1.2, 0.0, 1.2, 2.4]:
                tx = x_to_px(tick)
                t_col = (56, 189, 248) if tick == 0.0 else (148, 163, 184)
                draw.line([(tx, track_y + 8), (tx, track_y + 24)], fill=t_col, width=3)
                draw.text((tx - 24, track_y + 30), f"{tick:+.1f}m", fill=t_col, font=font_sm)

            # 3. Sleek Cart Chassis + Force Thruster Indicator
            cart_cx = x_to_px(x)
            cart_w, cart_h = 150, 62
            wheel_r = 22
            cart_bottom = track_y - wheel_r - 4
            cart_top = cart_bottom - cart_h
            cart_cy = (cart_top + cart_bottom) / 2

            if action == 1:  # Push Right
                draw.polygon(
                    [(cart_cx - cart_w / 2 - 55, cart_cy), (cart_cx - cart_w / 2 - 12, cart_cy - 18), (cart_cx - cart_w / 2 - 12, cart_cy + 18)],
                    fill=(249, 115, 22),
                )
                draw.polygon(
                    [(cart_cx + cart_w / 2 + 58, cart_cy), (cart_cx + cart_w / 2 + 16, cart_cy - 16), (cart_cx + cart_w / 2 + 16, cart_cy + 16)],
                    fill=(56, 189, 248),
                )
            else:  # Push Left
                draw.polygon(
                    [(cart_cx + cart_w / 2 + 55, cart_cy), (cart_cx + cart_w / 2 + 12, cart_cy - 18), (cart_cx + cart_w / 2 + 12, cart_cy + 18)],
                    fill=(249, 115, 22),
                )
                draw.polygon(
                    [(cart_cx - cart_w / 2 - 58, cart_cy), (cart_cx - cart_w / 2 - 16, cart_cy - 16), (cart_cx - cart_w / 2 - 16, cart_cy + 16)],
                    fill=(56, 189, 248),
                )

            draw.rounded_rectangle(
                [(cart_cx - cart_w / 2, cart_top), (cart_cx + cart_w / 2, cart_bottom)],
                radius=16,
                fill=(30, 64, 175),
                outline=(96, 165, 250),
                width=4,
            )
            draw.rounded_rectangle(
                [(cart_cx - cart_w / 2 + 16, cart_top + 10), (cart_cx + cart_w / 2 - 16, cart_top + 22)],
                radius=6,
                fill=(59, 130, 246),
            )

            # 4. Rotating Spoked Wheels
            wheel_angle = x * 5.0
            for wx_offset in [-44, 44]:
                wx = cart_cx + wx_offset
                wy = track_y - wheel_r
                draw.ellipse([(wx - wheel_r, wy - wheel_r), (wx + wheel_r, wy + wheel_r)], fill=(30, 41, 59), outline=(148, 163, 184), width=5)
                for sp in range(4):
                    ang = wheel_angle + sp * (math.pi / 2)
                    sx = wx + (wheel_r - 6) * math.cos(ang)
                    sy = wy + (wheel_r - 6) * math.sin(ang)
                    draw.line([(wx, wy), (sx, sy)], fill=(203, 213, 225), width=3)
                draw.ellipse([(wx - 6, wy - 6), (wx + 6, wy + 6)], fill=(56, 189, 248))

            # 5. Vertical Reference Line & Metallic Pole
            pivot_x, pivot_y = cart_cx, cart_top + 6
            pole_len = 280
            tip_x = pivot_x + pole_len * math.sin(theta)
            tip_y = pivot_y - pole_len * math.cos(theta)

            for dy in range(0, pole_len + 20, 18):
                draw.line([(pivot_x, pivot_y - dy), (pivot_x, pivot_y - dy - 8)], fill=(71, 85, 105), width=2)

            draw.line([(pivot_x, pivot_y), (tip_x, tip_y)], fill=(217, 119, 6), width=20)
            draw.line([(pivot_x, pivot_y), (tip_x, tip_y)], fill=(251, 191, 36), width=12)
            draw.ellipse([(tip_x - 16, tip_y - 16), (tip_x + 16, tip_y + 16)], fill=(254, 240, 138), outline=(245, 158, 11), width=4)
            draw.ellipse([(pivot_x - 14, pivot_y - 14), (pivot_x + 14, pivot_y + 14)], fill=(226, 232, 240), outline=(51, 65, 85), width=4)
            draw.ellipse([(pivot_x - 5, pivot_y - 5), (pivot_x + 5, pivot_y + 5)], fill=(15, 23, 42))

            # 6. Top Professional Telemetry Dashboard
            draw.rounded_rectangle([(40, 28), (W - 40, 195)], radius=18, fill=(22, 33, 55), outline=(51, 65, 85), width=3)

            draw.text((70, 46), "THE CURIOUS CARTPOLE  |  DQN AGENT (GREEDY ε = 0.0)", fill=(248, 250, 252), font=font_title)
            draw.text((70, 96), f"STEP: {step:03d} / 500", fill=(56, 189, 248), font=font_med)

            bar_x, bar_y, bar_w, bar_h = 290, 102, 420, 22
            draw.rounded_rectangle([(bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h)], radius=10, fill=(15, 23, 42), outline=(71, 85, 105), width=2)
            fill_w = max(12, int((step / 500.0) * bar_w))
            draw.rounded_rectangle([(bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h)], radius=10, fill=(34, 197, 94))

            draw.text(
                (70, 145),
                f"Pos (x): {x:+.2f} m   |   Vel (v): {x_dot:+.2f} m/s   |   Angle (θ): {math.degrees(theta):+.2f}°   |   AngVel (ω): {theta_dot:+.2f} rad/s",
                fill=(203, 213, 225),
                font=font_sm,
            )

            # Live Neural Q-Value Bars
            qx = 1040
            draw.text((qx, 46), "NEURAL Q-VALUE ESTIMATES", fill=(148, 163, 184), font=font_sm)
            q_max = max(abs(q_vals[0]), abs(q_vals[1]), 1.0)
            for idx, (lbl, val, col) in enumerate([
                ("LEFT  (0)", q_vals[0], (56, 189, 248) if action == 0 else (71, 85, 105)),
                ("RIGHT (1)", q_vals[1], (249, 115, 22) if action == 1 else (71, 85, 105)),
            ]):
                by = 86 + idx * 46
                draw.text((qx, by + 2), lbl, fill=(226, 232, 240), font=font_sm)
                bx = qx + 125
                bw = 260
                draw.rounded_rectangle([(bx, by), (bx + bw, by + 28)], radius=8, fill=(15, 23, 42))
                q_fill = max(14, int((max(val, 0) / (q_max * 1.05)) * bw))
                draw.rounded_rectangle([(bx, by), (bx + q_fill, by + 28)], radius=8, fill=col)
                draw.text((bx + bw + 14, by + 2), f"{val:.2f}", fill=(248, 250, 252), font=font_sm)

            frames.append(np.array(img.resize((OUT_W, OUT_H), PILImage.Resampling.LANCZOS)))

        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        step += 1

    env.close()
    imageio.mimsave(gif_path, frames, fps=30, loop=0)
    print(f"🎬 Custom HD Telemetry GIF recorded ({step} steps, Return: {total_reward:.0f}/500) -> {gif_path}")
    return total_reward


def plot_hyperparameter_sweep(sweep: dict, save_path=OUTPUT_DIR / "stage5_hyperparam_heatmap.png") -> None:
    """
    2-panel heatmap of the learning-rate x hidden-width sweep (results from src.experiments):
      - Panel A: Held-out test return, averaged over seeds (± SD across seeds)
      - Panel B: How many seeds reached a validation check >= 195, and the median episode it happened
    """
    _apply_publication_style()
    st = sweep["settings"]
    lrs, hidden_dims, n_seeds = st["learning_rates"], st["hidden_dims"], len(st["seeds"])
    summ = sweep["summary"]

    perf = np.zeros((len(lrs), len(hidden_dims)))
    reached = np.zeros((len(lrs), len(hidden_dims)))
    cells = {}
    for i, lr in enumerate(lrs):
        for j, h in enumerate(hidden_dims):
            c = summ[f"lr={lr:g}|hidden={h}"]
            cells[(i, j)] = c
            perf[i, j] = c["test_mean"]
            reached[i, j] = c["seeds_reaching_195"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)

    im0 = axes[0].imshow(perf, cmap="YlGnBu", vmin=0, vmax=500, aspect="auto")
    im1 = axes[1].imshow(reached, cmap="OrRd", vmin=0, vmax=n_seeds, aspect="auto")
    for ax in axes:
        ax.set_xticks(range(len(hidden_dims)))
        ax.set_xticklabels([str(h) for h in hidden_dims])
        ax.set_yticks(range(len(lrs)))
        ax.set_yticklabels([f"{lr:.0e}" for lr in lrs])
        ax.set_xlabel("Hidden Layer Dimension", fontsize=11)
        ax.set_ylabel("Learning Rate (α)", fontsize=11)
        ax.grid(False)

    axes[0].set_title(f"A. Held-out Test Return (mean of {n_seeds} seeds)", fontsize=12, fontweight="bold")
    plt.colorbar(im0, ax=axes[0], label="Mean Return (max 500)", fraction=0.046, pad=0.04)
    axes[1].set_title("B. Seeds with a Validation Check ≥ 195", fontsize=12, fontweight="bold")
    plt.colorbar(im1, ax=axes[1], label=f"Seeds (of {n_seeds})", fraction=0.046, pad=0.04)

    for (i, j), c in cells.items():
        col = "white" if perf[i, j] > 300 else "black"
        axes[0].text(j, i, f"{c['test_mean']:.1f}\n(±{c['test_sd_across_seeds']:.0f} across seeds)",
                     ha="center", va="center", color=col, fontweight="bold", fontsize=8.5)
        med = c["median_first_val_at_195"]
        txt = f"{c['seeds_reaching_195']}/{n_seeds}" + (f"\nmedian ep {med:.0f}" if med is not None else "\nnever")
        col = "white" if reached[i, j] > n_seeds / 2 else "black"
        axes[1].text(j, i, txt, ha="center", va="center", color=col, fontweight="bold", fontsize=9)

    fig.suptitle(f"Hyperparameter Sensitivity: Learning Rate × Network Width ({st['episodes']} episodes, {n_seeds} seeds)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"📊 Hyperparameter sweep heatmap saved to: {save_path}")


def _bar_with_seed_points(ax, labels, summaries, colors):
    """Bar = mean over seeds, error bar = SD across seeds, dots = individual seeds."""
    x = np.arange(len(labels))
    means = [s["test_mean"] for s in summaries]
    sds = [s["test_sd_across_seeds"] for s in summaries]
    bars = ax.bar(x, means, yerr=sds, capsize=7, color=colors, alpha=0.85, edgecolor="black", width=0.55)
    for xi, s in zip(x, summaries):
        pts = s["test_mean_per_seed"]
        jitter = np.linspace(-0.12, 0.12, len(pts)) if len(pts) > 1 else [0.0]
        ax.scatter(xi + np.array(jitter), pts, color="black", s=22, zorder=5)
    for b, m in zip(bars, means):
        # Mean printed inside the bar, near its base, so it never collides with the seed dots or error bar
        ax.text(b.get_x() + b.get_width() / 2, 12, f"mean {m:.1f}", ha="center", va="bottom",
                fontweight="bold", fontsize=9.5, color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.35, lw=0))
    ax.axhline(500, color="black", linestyle=":", linewidth=1.2)
    ax.axhline(195, color="gray", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 560)


def plot_buffer_sweep(sweep: dict, save_path=OUTPUT_DIR / "stage5_buffer_size.png") -> None:
    """Bar chart of held-out test return for each replay-buffer capacity (mean ± SD across seeds)."""
    _apply_publication_style()
    st = sweep["settings"]
    sizes = st["buffer_sizes"]
    summaries = [sweep["summary"][f"buffer={b}"] for b in sizes]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    _bar_with_seed_points(ax, [f"{b:,}" for b in sizes], summaries, ["#90CAF9", "#1E88E5", "#0D47A1"][: len(sizes)])
    ax.set_xlabel("Replay Buffer Capacity (transitions)", fontsize=11)
    ax.set_ylabel(f"Held-out Test Return ({st['test_episodes']}-ep mean)", fontsize=11)
    ax.set_title(f"Replay Capacity (α = {st['lr']:g}, hidden = {st['hidden_dim']}, {st['episodes']} episodes, "
                 f"{len(st['seeds'])} seeds)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"📊 Buffer-size comparison saved to: {save_path}")


def plot_architecture_comparison(arch_cmp: dict, save_path=OUTPUT_DIR / "stage5_architecture_comparison.png") -> None:
    """
    3-panel comparison across Shallow, Deep, and Wide DQN (results from src.experiments):
      - Panel A: Greedy validation curves (thin = single seed, thick = mean over seeds)
      - Panel B: Parameter count vs. held-out test return (± SD across seeds)
      - Panel C: Held-out test return per architecture with individual seeds
    """
    _apply_publication_style()
    colors = {"shallow": "#1565C0", "deep": "#D84315", "wide": "#2E7D32"}
    labels = {
        "shallow": "Shallow DQN (2×128 | 17.4k params)",
        "deep": "Deep DQN (256→128→64 | 42.6k params)",
        "wide": "Wide DQN (1×512 | 3.6k params)",
    }
    st = arch_cmp["settings"]
    archs = st["archs"]
    summ = arch_cmp["summary"]
    runs_by_arch = {a: [r for r in arch_cmp["runs"] if r["key"] == a] for a in archs}

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=300)

    for a in archs:
        curves = [np.array(r["validation_rewards"]) for r in runs_by_arch[a]]
        for c in curves:
            axes[0].plot(c[:, 0], c[:, 1], color=colors[a], linewidth=0.8, alpha=0.35)
        mean_curve = np.mean([c[:, 1] for c in curves], axis=0)
        axes[0].plot(curves[0][:, 0], mean_curve, "o-", color=colors[a], linewidth=2.2, markersize=4.5, label=labels[a])
    axes[0].axhline(195, color="gray", linestyle="--", linewidth=1.2, label="195 threshold (brief)")
    axes[0].axhline(500, color="black", linestyle=":", linewidth=1.3, label="Max Score (500)")
    axes[0].set_title("A. Validation Curves (thin = one seed)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Training Episode", fontsize=10.5)
    axes[0].set_ylabel("Mean Validation Return", fontsize=10.5)
    axes[0].set_ylim(0, 540)
    axes[0].legend(loc="upper left", fontsize=8.5)

    for a in archs:
        pk = summ[a]["params"] / 1000.0
        m, sd = summ[a]["test_mean"], summ[a]["test_sd_across_seeds"]
        axes[1].scatter(pk, m, s=220, color=colors[a], edgecolors="black", linewidth=1.5, zorder=5)
        axes[1].errorbar(pk, m, yerr=sd, fmt="none", ecolor=colors[a], elinewidth=1.8, capsize=5, zorder=4)
        axes[1].annotate(f"{a.upper()}\n({pk:.1f}k)", xy=(pk, m), xytext=(pk, m - 70 if m > 300 else m + 45),
                         ha="center", fontsize=9.5, fontweight="bold", color=colors[a])
    axes[1].axhline(195, color="gray", linestyle="--", linewidth=1.1)
    axes[1].axhline(500, color="black", linestyle=":", linewidth=1.2)
    axes[1].set_xlim(0, max(summ[a]["params"] for a in archs) / 1000.0 * 1.25)
    axes[1].set_ylim(0, 560)
    axes[1].set_title("B. Parameters vs. Test Return", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Trainable Parameters (Thousands)", fontsize=10.5)
    axes[1].set_ylabel("Held-out Test Return (mean ± SD across seeds)", fontsize=10.5)

    _bar_with_seed_points(axes[2], [a.upper() for a in archs], [summ[a] for a in archs], [colors[a] for a in archs])
    axes[2].set_ylabel(f"Held-out Test Return ({st['test_episodes']}-ep mean per seed)", fontsize=10.5)
    axes[2].set_title(f"C. Test Return per Seed ({len(st['seeds'])} seeds)", fontsize=12, fontweight="bold")

    fig.suptitle(f"Architecture Comparison: Depth vs. Width on CartPole-v1 ({st['episodes']} episodes, α = {st['lr']:g})",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"📊 3-Panel architecture comparison saved to: {save_path}")
