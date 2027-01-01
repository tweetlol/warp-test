import warp as wp
import numpy as np
import time


@wp.kernel
def gravity_step(
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    dt: float,
    grav_mag: float = 20.0
):
    i = wp.tid()
    position = pos[i]
    dist_sq = wp.length_sq(position) + 0.01  # softened distance
    acc = -grav_mag / dist_sq * wp.normalize(position)  # gravitational pull toward origin
    vel[i] = vel[i] + acc * dt
    pos[i] = pos[i] + vel[i] * dt

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def animate_particles(
    frames: list[np.ndarray],
    half_extent: float = 1.0,
    save_path: str | None = "particles.mp4",
):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    lim = half_extent
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    pts = frames[0]
    scatter = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=8, alpha=0.75)

    def update(frame_idx):
        p = frames[frame_idx]
        scatter._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
        ax.set_title(f"Frame {frame_idx + 1} / {len(frames)}")
        return (scatter,)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=30, blit=False)
    plt.tight_layout()

    if save_path is not None:
        anim.save(save_path, writer="ffmpeg", fps=30)
        plt.close(fig)
    else:
        plt.show()

    return anim


###########################################
#  M A I N  S I M U L A T I O N  L O O P  #
###########################################



def main():
    export_name = "grav-balls"
    num_particles = 4096
    dt = 1.0 / 240.0
    num_steps = 1500
    record_every = 3  # Saves every third frame
    half_extent = 10.0

    # initial conditions
    rng = np.random.default_rng(42)

    # 1. Sample positions in a thin galactic disc around the origin (xy-plane)
    G_M = 20.0
    softening = 0.01
    inner_r = 0.5
    outer_r = 9.0

    # sqrt(uniform) gives uniform area density; raise uniform to ~0.7-1.0 for a denser core
    u = rng.uniform(0.0, 1.0, size=num_particles)
    r = inner_r + (outer_r - inner_r) * (u ** 0.7)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_particles)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = rng.normal(0.0, 0.15, size=num_particles)  # thin vertical thickness

    init_pos = np.stack([x, y, z], axis=1).astype(np.float32)

    # 2. Compute circular orbital speed from your exact softened force law
    r_3d_sq = x**2 + y**2 + z**2
    r_3d = np.sqrt(r_3d_sq)
    acc_mag = G_M / (r_3d_sq + softening)
    v_circ = np.sqrt(r * acc_mag * (r / r_3d))

    # Tangential unit vector in the xy-plane (counter-clockwise)
    tx = -np.sin(theta)
    ty = np.cos(theta)

    vx = v_circ * tx + rng.normal(0.0, 0.05, size=num_particles)
    vy = v_circ * ty + rng.normal(0.0, 0.05, size=num_particles)
    vz = rng.normal(0.0, 0.03, size=num_particles)

    init_vel = np.stack([vx, vy, vz], axis=1).astype(np.float32)

    pos = wp.array(init_pos, dtype=wp.vec3)
    vel = wp.array(init_vel, dtype=wp.vec3)
    # end initial conditions


    # Record initial state before step 0, then snapshots during the loop
    frames = [pos.numpy().copy()]

    for step in range(num_steps):
        wp.launch(
            gravity_step,
            dim=num_particles,
            inputs=[pos, vel, dt, G_M]
        )

        # records every third timestep for animation
        if (step + 1) % record_every == 0:
            frames.append(pos.numpy().copy())

    anim = animate_particles(frames, half_extent=half_extent, save_path=f"{export_name}.mp4")
    _ = anim

    print(pos.numpy())


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    elapsed = time.perf_counter() - start
    print(f"simulation time: {elapsed:.2f} sec")