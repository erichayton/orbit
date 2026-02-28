import numpy as np

import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
from datetime import datetime, timezone

# ================================================================
# Constants
# ================================================================
mu = 398600.4418          # km^3/s^2
omega_earth = 7.2921159e-5  # rad/s
Re = 6378.137             # km

# ================================================================
# Orbit parameters 
# ================================================================
r_perigee_target = 7000     # km
e_target = 0.7              # eccentricity
i_target = np.deg2rad(30)   # inclination
RAAN_target = np.deg2rad(40)
arg_perigee_target = np.deg2rad(0)

# Semi-major axis and apogee
a_target = r_perigee_target / (1 - e_target)
r_apogee_target = a_target * (1 + e_target)

# Velocities at perigee and apogee
v_perigee = np.sqrt(mu * (2 / r_perigee_target - 1 / a_target))
v_apogee = np.sqrt(mu * (2 / r_apogee_target - 1 / a_target))


# ================================================================
# Build tilted orbit state vector at perigee (perifocal -> ECI)
# ================================================================
r_pf = np.array([r_perigee_target, 0, 0])
v_pf = np.array([0, v_perigee, 0])

R3_W = np.array([
    [ np.cos(RAAN_target), -np.sin(RAAN_target), 0],
    [ np.sin(RAAN_target),  np.cos(RAAN_target), 0],
    [ 0, 0, 1]
])
R1_i = np.array([
    [1, 0, 0],
    [0, np.cos(i_target), -np.sin(i_target)],
    [0, np.sin(i_target),  np.cos(i_target)]
])
R3_w = np.array([
    [ np.cos(arg_perigee_target), -np.sin(arg_perigee_target), 0],
    [ np.sin(arg_perigee_target),  np.cos(arg_perigee_target), 0],
    [0,0,1]
])
Q = R3_W @ R1_i @ R3_w
r_eci = Q @ r_pf
v_eci = Q @ v_pf

# ================================================================
# Epoch and GMST
# ================================================================
state_epoch = datetime(2026, 2, 27, 12, 0, 0, tzinfo=timezone.utc)

def utc_to_julian_date(dt):
    year = dt.year
    month = dt.month
    day = dt.day + (dt.hour + dt.minute/60 + dt.second/3600)/24
    if month <= 2:
        year -= 1
        month += 12
    A = int(year/100)
    B = 2 - A + int(A/4)
    JD = int(365.25*(year + 4716)) + int(30.6001*(month + 1)) + day + B - 1524.5
    return JD

def julian_date_to_gmst(JD):
    GMST_deg = 280.46061837 + 360.98564736629*(JD-2451545.0)
    GMST_deg = GMST_deg % 360
    return np.deg2rad(GMST_deg)

JD = utc_to_julian_date(state_epoch)
gmst = julian_date_to_gmst(JD)

# ================================================================
# Convert ECI -> ECR
# ================================================================
R3 = np.array([
    [ np.cos(gmst), np.sin(gmst), 0],
    [-np.sin(gmst), np.cos(gmst), 0],
    [0,0,1]
])
r_ecr = R3 @ r_eci
v_ecr = R3 @ (v_eci - np.cross([0,0,omega_earth], r_eci))

state_tilted_elliptical = {
    "epoch": state_epoch,
    "r_ecr": r_ecr,
    "v_ecr": v_ecr
}

# ================================================================
# Helper functions
# ================================================================
def ecr_to_eci(r_ecr, v_ecr, gmst):
    R3 = np.array([
        [ np.cos(gmst), -np.sin(gmst), 0],
        [ np.sin(gmst),  np.cos(gmst), 0],
        [ 0, 0, 1]
    ])
    r_eci = R3 @ r_ecr
    omega_vec = np.array([0,0,omega_earth])
    v_eci = R3 @ v_ecr + np.cross(omega_vec, r_eci)
    return r_eci, v_eci

def state_to_orbital_elements(r, v):
    r_norm = np.linalg.norm(r)
    v_norm = np.linalg.norm(v)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    n = np.cross([0,0,1], h)
    n_norm = np.linalg.norm(n)
    e_vec = (1/mu)*((v_norm**2 - mu/r_norm)*r - np.dot(r,v)*v)
    e = np.linalg.norm(e_vec)
    energy = v_norm**2/2 - mu/r_norm
    a = -mu/(2*energy)
    i = np.arccos(np.clip(h[2]/h_norm, -1.0, 1.0))
    RAAN = np.arccos(np.clip(n[0]/n_norm, -1.0, 1.0)) if n_norm>1e-8 else 0
    if n[1] < 0:
        RAAN = 2*np.pi - RAAN
    arg_perigee = np.arccos(np.clip(np.dot(n,e_vec)/(n_norm*e), -1.0,1.0)) if e>1e-8 else 0
    if e_vec[2] < 0:
        arg_perigee = 2*np.pi - arg_perigee
    true_anomaly = np.arccos(np.clip(np.dot(e_vec,r)/(e*r_norm), -1.0,1.0)) if e>1e-8 else 0
    if np.dot(r,v) < 0:
        true_anomaly = 2*np.pi - true_anomaly
    return a, e, i, RAAN, arg_perigee, true_anomaly

def generate_orbit(a, e, i, RAAN, arg_perigee, num_points=500):
    theta = np.linspace(0, 2*np.pi, num_points)
    r = (a*(1 - e**2)) / (1 + e*np.cos(theta))
    x_pf = r * np.cos(theta)
    y_pf = r * np.sin(theta)
    z_pf = np.zeros_like(x_pf)
    orbit_pf = np.vstack((x_pf, y_pf, z_pf))
    R3_W = np.array([
        [ np.cos(RAAN), -np.sin(RAAN), 0],
        [ np.sin(RAAN),  np.cos(RAAN), 0],
        [ 0,0,1]
    ])
    R1_i = np.array([
        [1,0,0],
        [0,np.cos(i), -np.sin(i)],
        [0,np.sin(i), np.cos(i)]
    ])
    R3_w = np.array([
        [ np.cos(arg_perigee), -np.sin(arg_perigee),0],
        [ np.sin(arg_perigee), np.cos(arg_perigee),0],
        [0,0,1]
    ])
    Q = R3_W @ R1_i @ R3_w
    orbit_eci = Q @ orbit_pf
    return orbit_eci, theta, r


r_eci, v_eci = ecr_to_eci(r_ecr, v_ecr, gmst)
a, e, i, RAAN, arg_perigee, true_anomaly = state_to_orbital_elements(r_eci, v_eci)
orbit_eci, theta, r_polar = generate_orbit(a, e, i, RAAN, arg_perigee)
r_perigee = a * (1 - e)
r_apogee = a * (1 + e)
v_perigee = np.sqrt(mu * (2/r_perigee - 1/a))
v_apogee = np.sqrt(mu * (2/r_apogee - 1/a))
r_mag_m = np.linalg.norm(r_eci)*1000
v_mag_m = np.linalg.norm(v_eci)*1000
mu_m = mu*1e9
specific_energy = v_mag_m**2/2 - mu_m/r_mag_m
escape_velocity = np.sqrt(2*mu_m/r_mag_m)
b = a * np.sqrt(1 - e**2)
v_current = np.linalg.norm(v_eci)
r_current = np.linalg.norm(r_eci)
h_apogee = r_apogee - Re
h_perigee = r_perigee - Re

if specific_energy < 0:
    orbit_type = "Elliptical (bound)"
elif np.isclose(specific_energy,0, atol=1e-6):
    orbit_type = "Parabolic"
else:
    orbit_type = "Hyperbolic (escape)"

print(f"Semi-major axis: {a_target:.2f} km")
print(f"Semi-minor axis: {b:.2f} km")
print(f"Current radius: {r_current:.2f} km")
print(f"Current speed: {v_current:.4f} km/s")
print(f"Apogee altitude: {h_apogee:.2f} km")
print(f"Perigee altitude: {h_perigee:.2f} km")
print(f"Orbit type: {orbit_type}")
print(f"Perigee: r = {r_perigee:.2f} km, v = {v_perigee:.4f} km/s")
print(f"Apogee : r = {r_apogee:.2f} km, v = {v_apogee:.4f} km/s")
print(f"Specific orbital energy: {specific_energy:.3f} J/kg")
print(f"Escape velocity at current r: {escape_velocity:.2f} m/s")


# ================================================================
# 3D Orbit Plot
# ================================================================
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')
ax.plot(orbit_eci[0], orbit_eci[1], orbit_eci[2])


# Draw Earth sphere
u = np.linspace(0,2*np.pi,50)
v_sphere = np.linspace(0,np.pi,50)
x = Re*np.outer(np.cos(u), np.sin(v_sphere))
y = Re*np.outer(np.sin(u), np.sin(v_sphere))
z = Re*np.outer(np.ones(np.size(u)), np.cos(v_sphere))
ax.plot_surface(x, y, z, color='green', alpha=0.3)

ax.set_xlabel('ECI X (km)')
ax.set_ylabel('ECI Y (km)')
ax.set_zlabel('ECI Z (km)')

ax.set_box_aspect([1,1,1])

def set_equal_3d(ax, X, Y, Z):
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
    mid_x = (X.max()+X.min()) * 0.5
    mid_y = (Y.max()+Y.min()) * 0.5
    mid_z = (Z.max()+Z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

set_equal_3d(ax, orbit_eci[0], orbit_eci[1], orbit_eci[2])

# ================================================================
# Polar Plot with Earth
# ================================================================
plt.figure()
ax = plt.subplot(111, projection='polar')
ax.plot(theta, r_polar, label="Orbit")
theta_earth = np.linspace(0,2*np.pi,500)
r_earth = np.full_like(theta_earth, Re)
ax.plot(theta_earth, r_earth, color='green', linewidth=2, label="Earth")
ax.fill(theta_earth, r_earth, color='green', alpha=0.2)

# Mark perigee and apogee
#ax.plot([0],[r_perigee],'ro', label='Perigee')
#ax.plot([np.pi],[r_apogee],'mo', label='Apogee')



plt.show()
