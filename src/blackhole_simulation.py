import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ===============================
# Black Hole + Disk Parameters
# ===============================
EVENT_HORIZON_RADIUS = 1.2
DISK_INNER_RADIUS = 2.0
DISK_OUTER_RADIUS = 8.0
TIDAL_RADIUS = 3.5

G = 1.0
M = 4.3e6
dt = 0.0005

# ===============================
# Accretion Disk
# ===============================
num_rings = 20
points_per_ring = 60
radii = np.linspace(DISK_INNER_RADIUS, DISK_OUTER_RADIUS, num_rings)
angles = np.linspace(0, 2 * np.pi, points_per_ring)
angular_speeds = 1 / np.sqrt(radii)

# ===============================
# Star Initial State
# ===============================
star_pos = np.array([9.0, 0.0, 1.5], dtype=float)
star_vel = np.array([0.0, 1.1, -0.25], dtype=float)

star_mass = 1.0
prev_mass = star_mass
star_alive = True

# Luminosity proxy
luminosity = 0.0

# Trail
trail_x, trail_y, trail_z = [], [], []

# ===============================
# Visualization Setup
# ===============================
fig = plt.figure(figsize=(9, 9))
ax = fig.add_subplot(111, projection="3d")
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)
ax.set_zlim(-6, 6)

ax.set_title("3D Black Hole Accretion & Tidal Disruption (Scaled)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

# ===============================
# Event Horizon
# ===============================
u, v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
bh_x = EVENT_HORIZON_RADIUS * np.cos(u) * np.sin(v)
bh_y = EVENT_HORIZON_RADIUS * np.sin(u) * np.sin(v)
bh_z = EVENT_HORIZON_RADIUS * np.cos(v)
ax.plot_surface(bh_x, bh_y, bh_z, color="black", alpha=0.95)

# ===============================
# Accretion Disk Objects
# ===============================
disk_lines = []
for i, r in enumerate(radii):
    line, = ax.plot(
        r * np.cos(angles),
        r * np.sin(angles),
        np.zeros_like(angles),
        color=(1.0, 0.5, 0.0),
        linewidth=1
    )
    disk_lines.append(line)

# ===============================
# Star + Trail
# ===============================
star_dot, = ax.plot([], [], [], 'o', color="white")
star_trail, = ax.plot([], [], [], '-', color="white", alpha=0.6)

# ===============================
# Update Function
# ===============================
def update(frame):
    global star_pos, star_vel, star_mass, prev_mass, luminosity, star_alive

    # Rotate disk + adjust brightness
    for i, r in enumerate(radii):
        shift = angular_speeds[i] * frame * 0.02
        x = r * np.cos(angles + shift)
        y = r * np.sin(angles + shift)

        # Inner disk glows more with luminosity
        glow = min(1.0, luminosity * (DISK_OUTER_RADIUS / r))
        color = (1.0, 0.4 + 0.6 * glow, 0.0)

        disk_lines[i].set_data(x, y)
        disk_lines[i].set_3d_properties(np.zeros_like(x))
        disk_lines[i].set_color(color)

    if star_alive:
        r = np.linalg.norm(star_pos)

        # Gravity
        accel = -G * M * star_pos / r**3

        # Velocity Verlet
        star_vel += 0.5 * accel * dt
        star_pos += star_vel * dt
        accel_new = -G * M * star_pos / np.linalg.norm(star_pos)**3
        star_vel += 0.5 * accel_new * dt

        # Tidal disruption
        if r < TIDAL_RADIUS:
            star_mass *= 0.998
            star_vel *= 0.995

        # Luminosity from mass loss rate
        luminosity = max(0.0, prev_mass - star_mass) * 50
        prev_mass = star_mass

        # Death condition
        if r < EVENT_HORIZON_RADIUS or star_mass < 0.05:
            star_alive = False

        # Trail
        MAX_TRAIL = 300

        trail_x.append(star_pos[0])
        trail_y.append(star_pos[1])
        trail_z.append(star_pos[2])

        trail_x[:] = trail_x[-MAX_TRAIL:]
        trail_y[:] = trail_y[-MAX_TRAIL:]
        trail_z[:] = trail_z[-MAX_TRAIL:]


        # Visuals
        star_dot.set_data([star_pos[0]], [star_pos[1]])
        star_dot.set_3d_properties([star_pos[2]])
        star_dot.set_markersize(15 * star_mass)
        star_dot.set_color((1.0, 1.0 - luminosity, 1.0 - luminosity))

        star_trail.set_data(trail_x, trail_y)
        star_trail.set_3d_properties(trail_z)

    ax.view_init(elev=25, azim=0.12 * frame)

    return disk_lines + [star_dot, star_trail]

ani = FuncAnimation(fig, update, frames=500, interval=120, blit=False)
plt.show()
