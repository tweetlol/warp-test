import numpy as np
import warp as wp

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

wp.init()  # Initializes Warp and detects available CPU / CUDA devices


@wp.func
def resolve_box_collision(
    x: wp.vec3,
    v: wp.vec3,
    radius: float,
    half_extent: float,
    restitution: float,
):
    """Reflects velocity and clamps position inside [-half_extent, half_extent]^3."""
    bound = half_extent - radius
    for axis in range(3):
        if x[axis] < -bound:
            x[axis] = -bound
            if v[axis] < 0.0:
                v[axis] = -restitution * v[axis]
        elif x[axis] > bound:
            x[axis] = bound
            if v[axis] > 0.0:
                v[axis] = -restitution * v[axis]
    return x, v


@wp.kernel
def integrate_and_bounds(
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    forces: wp.vec3,
    dt: float,
    radius: float,
    half_extent: float,
    restitution: float,
):
    # Each launched thread owns one particle index in [0, num_particles).
    tid = wp.tid()

    x = pos[tid]
    v = vel[tid]

    # Semi-implicit Euler integration
    v = v + forces * dt
    x = x + v * dt

    # Container wall / floor collisions
    x, v = resolve_box_collision(x, v, radius, half_extent, restitution)

    pos[tid] = x
    vel[tid] = v


@wp.kernel
def collide_particles(
    grid: wp.uint64,
    pos_in: wp.array[wp.vec3],
    vel_in: wp.array[wp.vec3],
    vel_out: wp.array[wp.vec3],
    radius: float,
    stiffness: float,
    damping: float,
    dt: float,
):
    tid = wp.tid()
    x_i = pos_in[tid]
    v_i = vel_in[tid]

    min_dist = 2.0 * radius
    search_radius = min_dist * 1.25

    # Query nearby points in the hash grid around x_i
    query = wp.hash_grid_query(grid, x_i, search_radius)
    neighbor_idx = int(0)
    acc = wp.vec3(0.0, 0.0, 0.0)

    while wp.hash_grid_query_next(query, neighbor_idx):
        if neighbor_idx == tid:
            continue

        x_j = pos_in[neighbor_idx]
        delta = x_i - x_j
        dist = wp.length(delta)

        if 0.0 < dist < min_dist:
            normal = delta / dist
            overlap = min_dist - dist

            # Relative velocity along contact normal
            v_j = vel_in[neighbor_idx]
            rel_vel_n = wp.dot(v_i - v_j, normal)

            # Spring repulsion minus normal damping
            f_mag = stiffness * overlap - damping * rel_vel_n
            if f_mag < 0.0:
                f_mag = 0.0

            acc = acc + normal * f_mag

    # Write updated velocity to vel_out so threads don't race while reading vel_in
    vel_out[tid] = v_i + acc * dt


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


def main():
    num_particles = 4096
    dt = 1.0 / 240.0
    num_steps = 1500
    record_every = 3  # Saves every third frame
    radius = 0.04
    half_extent = 1.0
    omega = 0.01 # wind angular frequency
    A = 3 # wind amplitude

    # external forces
    gravity = wp.vec3(0.0, 0.0, -10.0)
    wind = wp.vec3(A*np.cos(0.0), A*np.sin(0.0), 0.0)
    forces = gravity + wind

    # initial positions form a cube
    rng = np.random.default_rng(7)
    init_pos = rng.uniform(-0.7, 0.7, size=(num_particles, 3)).astype(np.float32)
    init_vel = rng.uniform(-0.5, 0.5, size=(num_particles, 3)).astype(np.float32)
    #####

    # initial positions form a sphere of simple distribution (ignores collisions on generation)
    #max_radius = 0.55
    #center = np.array([0.0, 0.25, 0.0], dtype=np.float32)

    #rng = np.random.default_rng(7)
    #dirs = rng.normal(size=(num_particles, 3)).astype(np.float32)
    #dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    #radii = max_radius * np.cbrt(rng.random((num_particles, 1), dtype=np.float32))

    #init_pos = center + dirs * radii
    #init_vel = rng.uniform(-0.5, 0.5, size=(num_particles, 3)).astype(np.float32)
    #####

    # initial positions for a sphere of a complicated distribution (no collisions on generation)
    #max_radius = 0.55
    #center = np.array([0.0, 0.25, 0.0], dtype=np.float32)  # slightly above the floor

    #rng = np.random.default_rng(7)

    ## 1. Sample uniform random directions on the unit sphere via Gaussian vectors
    #dirs = rng.normal(size=(num_particles, 3)).astype(np.float32)
    #norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    #dirs /= np.maximum(norms, 1e-8)

    ## 2. Cube-root scaling for uniform volume distribution inside a solid ball
    #u = rng.random((num_particles, 1), dtype=np.float32)
    #radii = max_radius * np.cbrt(u)

    #init_pos = center + dirs * radii
    #init_vel = rng.uniform(-0.5, 0.5, size=(num_particles, 3)).astype(np.float32)
    #####

    pos = wp.array(init_pos, dtype=wp.vec3)
    vel = wp.array(init_vel, dtype=wp.vec3)
    vel_next = wp.zeros(num_particles, dtype=wp.vec3)

    grid = wp.HashGrid(dim_x=64, dim_y=64, dim_z=64)
    cell_size = 2.0 * radius

    # Record initial state before step 0, then snapshots during the loop
    frames = [pos.numpy().copy()]

    for step in range(num_steps):
        wp.launch(
            kernel=integrate_and_bounds,
            dim=num_particles,
            inputs=[pos, vel, forces, dt, radius, half_extent, 0.6],
        )

        grid.build(pos, radius=cell_size)

        wp.launch(
            kernel=collide_particles,
            dim=num_particles,
            inputs=[grid.id, pos, vel, vel_next, radius, 1500.0, 12.0, dt],
        )



        vel, vel_next = vel_next, vel

        wind = wp.vec3(A*np.cos(step * omega), A*np.sin(step * omega), 0.0)
        forces = gravity + wind

        if (step + 1) % record_every == 0:
            frames.append(pos.numpy().copy())

    anim = animate_particles(frames, half_extent=half_extent, save_path="particles.mp4")
    _ = anim

if __name__ == "__main__":
    main()