"""High-fidelity Genesis 1.4.7 photorealistic renderer for Figure 1 (Teaser).
Reconstructs exact logged quadrotor pose, under-belly 5 cm hook, cable, and payload
from runs/v2_full/teaser_3d_trace.json (180-deg Whip U-Turn, m_p=0.52 kg unknown + gusts).
Produces raw high-resolution Genesis renders + exact camera metadata for vector composition.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import genesis as gs


def rot_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def z_axis_to_rot(vec: np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation matrix whose local +z axis aligns with unit(vec)."""
    z = vec / max(float(np.linalg.norm(vec)), 1e-8)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= max(float(np.linalg.norm(x)), 1e-8)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def build_lab_studio(scene: gs.Scene, show_turnaround: bool = True) -> None:
    """Clean architectural robotics lab: tiled matte floor, soft studio backdrop, target ring."""
    # Main matte concrete floor
    scene.add_entity(
        gs.morphs.Box(size=(16.0, 12.0, 0.04), pos=(0.5, 0.5, -0.02), fixed=True),
        surface=gs.surfaces.Rough(color=(0.76, 0.78, 0.80), roughness=0.88),
    )
    # Subtle architectural floor tile seams (every 0.60 m)
    seam_surf = gs.surfaces.Rough(color=(0.64, 0.67, 0.70), roughness=0.92)
    for gx in np.arange(-2.4, 3.61, 0.60):
        scene.add_entity(
            gs.morphs.Box(size=(0.008, 7.0, 0.002), pos=(float(gx), 0.5, 0.0006), fixed=True),
            surface=seam_surf,
        )
    for gy in np.arange(-2.4, 3.61, 0.60):
        scene.add_entity(
            gs.morphs.Box(size=(7.0, 0.008, 0.002), pos=(0.5, float(gy), 0.0006), fixed=True),
            surface=seam_surf,
        )

    # Clean matte studio backdrop wall
    scene.add_entity(
        gs.morphs.Box(size=(16.0, 0.05, 8.0), pos=(0.5, 2.8, 3.8), fixed=True),
        surface=gs.surfaces.Rough(color=(0.78, 0.80, 0.83), roughness=0.95),
    )
    # Subtle baseboard trim
    scene.add_entity(
        gs.morphs.Box(size=(16.0, 0.03, 0.06), pos=(0.5, 2.77, 0.03), fixed=True),
        surface=gs.surfaces.Rough(color=(0.62, 0.65, 0.69), roughness=0.85),
    )

    # Glowing cyan concentric target beacon at (0, 0, 0)
    scene.add_entity(
        gs.morphs.Cylinder(radius=0.145, height=0.003, pos=(0.0, 0.0, 0.002), fixed=True),
        surface=gs.surfaces.Emission(color=(0.12, 0.82, 0.92)),
    )
    scene.add_entity(
        gs.morphs.Cylinder(radius=0.105, height=0.004, pos=(0.0, 0.0, 0.0025), fixed=True),
        surface=gs.surfaces.Rough(color=(0.76, 0.78, 0.80), roughness=0.88),
    )
    scene.add_entity(
        gs.morphs.Cylinder(radius=0.055, height=0.005, pos=(0.0, 0.0, 0.003), fixed=True),
        surface=gs.surfaces.Emission(color=(0.22, 0.90, 0.98)),
    )

    if show_turnaround:
        scene.add_entity(
            gs.morphs.Cylinder(radius=0.045, height=0.003, pos=(1.25, 0.0, 0.002), fixed=True),
            surface=gs.surfaces.Rough(color=(0.28, 0.32, 0.38), roughness=0.6),
        )


def add_detailed_quad_and_load(
    scene: gs.Scene,
    dq: np.ndarray,
    R: np.ndarray,
    pp: np.ndarray,
    accent_rgb: Tuple[float, float, float] = (0.14, 0.78, 0.88),
) -> None:
    """Place a high-detail research X-quadrotor (1.0 kg, arm=0.20 m, 5 cm hook), taut cable, and 5 cm payload."""
    surf_carbon = gs.surfaces.Plastic(color=(0.14, 0.16, 0.19), roughness=0.38)
    surf_body   = gs.surfaces.Plastic(color=(0.20, 0.23, 0.27), roughness=0.32)
    surf_deck   = gs.surfaces.Metal(color=(0.78, 0.81, 0.85), roughness=0.28)
    surf_motor  = gs.surfaces.Metal(color=(0.11, 0.13, 0.16), roughness=0.25)
    surf_cap    = gs.surfaces.Metal(color=(0.82, 0.84, 0.88), roughness=0.20)
    surf_rotor  = gs.surfaces.Glass(color=(0.18, 0.21, 0.25), roughness=0.45, ior=1.02)
    surf_led    = gs.surfaces.Emission(color=accent_rgb)
    surf_cable  = gs.surfaces.Rough(color=(0.12, 0.14, 0.17), roughness=0.65)
    surf_load   = gs.surfaces.Plastic(color=(0.90, 0.91, 0.93), roughness=0.22)

    q_quad = rot_to_quat_wxyz(R)

    def place_local(morph_fn, local_pos: np.ndarray, local_R: np.ndarray | None, surf) -> None:
        w_pos = dq + R @ local_pos
        w_R = R if local_R is None else (R @ local_R)
        scene.add_entity(morph_fn(pos=tuple(w_pos), quat=rot_to_quat_wxyz(w_R), fixed=True), surface=surf)

    # Central avionics body + brushed top plate + front/side LED accents
    place_local(lambda **kw: gs.morphs.Box(size=(0.145, 0.125, 0.042), **kw), np.array([0.0, 0.0, 0.0]), None, surf_body)
    place_local(lambda **kw: gs.morphs.Box(size=(0.115, 0.095, 0.014), **kw), np.array([0.0, 0.0, 0.026]), None, surf_deck)
    place_local(lambda **kw: gs.morphs.Box(size=(0.065, 0.130, 0.012), **kw), np.array([0.01, 0.0, 0.002]), None, surf_led)

    # 2 crossed carbon-fiber X-arms at ±45 deg (exact arm reach = 0.20 m -> diagonal span = 0.40 m)
    for ang_deg in (45.0, -45.0):
        c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        place_local(lambda **kw: gs.morphs.Box(size=(0.41, 0.016, 0.011), **kw), np.array([0.0, 0.0, -0.002]), Rz, surf_carbon)

    # 4 brushless motor bells + silver hubs + translucent spinning rotor blur disks
    arm_xy = 0.20 / math.sqrt(2.0)  # 0.1414 m exact match to quadrotor.urdf
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            mp = np.array([sx * arm_xy, sy * arm_xy, 0.012])
            place_local(lambda **kw: gs.morphs.Cylinder(radius=0.018, height=0.026, **kw), mp, None, surf_motor)
            place_local(lambda **kw: gs.morphs.Cylinder(radius=0.009, height=0.008, **kw), mp + np.array([0, 0, 0.016]), None, surf_cap)
            place_local(lambda **kw: gs.morphs.Cylinder(radius=0.092, height=0.003, **kw), mp + np.array([0, 0, 0.014]), None, surf_rotor)

    # Exact 5 cm under-belly metallic hook rod [0, 0, -0.05]
    place_local(lambda **kw: gs.morphs.Cylinder(radius=0.006, height=0.036, **kw), np.array([0.0, 0.0, -0.034]), None, surf_cap)
    hook_w = dq + R @ np.array([0.0, 0.0, -0.05])
    scene.add_entity(gs.morphs.Sphere(radius=0.009, pos=tuple(hook_w), fixed=True), surface=surf_motor)

    # Exact taut cable cylinder connecting world hook p_h -> payload center p_p
    c_vec = pp - hook_w
    c_len = float(np.linalg.norm(c_vec))
    c_mid = 0.5 * (hook_w + pp)
    c_R = z_axis_to_rot(c_vec)
    scene.add_entity(
        gs.morphs.Cylinder(radius=0.0048, height=max(c_len - 0.04, 0.05), pos=tuple(c_mid), quat=rot_to_quat_wxyz(c_R), fixed=True),
        surface=surf_cable,
    )

    # Satin ceramic-white spherical payload (r = 5.2 cm) + top eyelet collar
    scene.add_entity(gs.morphs.Sphere(radius=0.054, pos=tuple(pp), fixed=True), surface=surf_load)
    collar_p = pp - (c_vec / max(c_len, 1e-6)) * 0.052
    scene.add_entity(
        gs.morphs.Cylinder(radius=0.012, height=0.012, pos=tuple(collar_p), quat=rot_to_quat_wxyz(c_R), fixed=True),
        surface=surf_motor,
    )


def render_scene_frame(
    poses: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cam_pos: Tuple[float, float, float],
    cam_lookat: Tuple[float, float, float],
    cam_fov: float,
    res: Tuple[int, int],
    show_turnaround: bool,
    use_raytracer: bool,
    spp: int = 48,
) -> np.ndarray:
    """Build a fresh Genesis scene with rich studio directional lighting + shadows and render RGB."""
    renderer = gs.renderers.Rasterizer()
    scene = gs.Scene(
        renderer=renderer,
        vis_options=gs.options.VisOptions(
            ambient_light=(0.26, 0.28, 0.31),
            shadow=True,
            plane_reflection=False,
            background_color=(0.78, 0.80, 0.83),
            lights=[
                {"type": "directional", "dir": (-0.45, 0.55, -0.78), "color": (1.00, 0.99, 0.96), "intensity": 3.4},
                {"type": "directional", "dir": (0.65, 0.40, -0.50),  "color": (0.86, 0.92, 1.00), "intensity": 1.3},
            ],
        ),
        show_viewer=False,
    )
    build_lab_studio(scene, show_turnaround=show_turnaround)
    for dq, R, pp in poses:
        add_detailed_quad_and_load(scene, dq, R, pp)

    cam = scene.add_camera(res=res, pos=cam_pos, lookat=cam_lookat, fov=cam_fov, spp=spp, denoise=True)
    scene.build()
    rgb = cam.render()[0]
    arr = np.asarray(rgb, dtype=np.uint8)
    del scene
    return arr


def composite_frame(bg: np.ndarray, frame: np.ndarray, acc: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-composite foreground pixels (diff > threshold from bg) onto accumulator."""
    diff = np.abs(frame.astype(np.float32) - bg.astype(np.float32)).max(axis=-1)
    mask = np.clip((diff - 4.0) / 14.0, 0.0, 1.0)[..., None] * alpha
    return (acc.astype(np.float32) * (1.0 - mask) + frame.astype(np.float32) * mask).astype(np.uint8)


def main() -> None:
    out_dir = Path("runs/v2_full/fig1_genesis_renders")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = json.loads(Path("runs/v2_full/teaser_3d_trace.json").read_text(encoding="utf-8"))
    sv, lq = trace["sv_mppi"], trace["lqr"]

    gs.init(backend=gs.gpu, logging_level="warning")

    # Panel (a): Elevated architectural studio camera showing BOTH tiled floor target ring + full maneuver
    # 3 cleanly separated real timestamps + subtle outbound approach frame:
    # t1 Approach (idx=30, t=0.60s, dq_x=+0.35), t2 Brake (idx=76, t=1.52s, dq_x=+0.57, pp_x=+1.21),
    # t3 Recover (idx=138, t=2.76s, dq_x=+0.12, pp_x=+0.28), t4 Settle (idx=280, t=5.60s, dq_x=0.00, pp_x=+0.03)
    strob_indices = [30, 76, 138, 280]
    strob_alphas  = [0.46, 0.96, 0.78, 1.00]
    cam_a = dict(pos=(0.48, -3.85, 2.05), lookat=(0.48, 0.0, 1.08), fov=38.0, res=(3000, 1800))

    print("[Render] Panel (a) background plate...", flush=True)
    bg_a = render_scene_frame([], cam_a["pos"], cam_a["lookat"], cam_a["fov"], cam_a["res"], True, False)
    Image.fromarray(bg_a).save(out_dir / "panel_a_bg.png")

    acc_a = bg_a.copy()
    for idx, alp in zip(strob_indices, strob_alphas):
        print(f"[Render] Panel (a) pose idx={idx} (t={sv['t'][idx]:.2f}s, alpha={alp})...", flush=True)
        pose = [(np.array(sv["dq"][idx]), np.array(sv["R"][idx]), np.array(sv["pp"][idx]))]
        fr = render_scene_frame(pose, cam_a["pos"], cam_a["lookat"], cam_a["fov"], cam_a["res"], True, False)
        acc_a = composite_frame(bg_a, fr, acc_a, alp)
    Image.fromarray(acc_a).save(out_dir / "panel_a_stroboscopic.png")

    # Panel (b): 2x2 Matched-Stage Comparison (EXACT same camera showing full quadrotor + payload + floor target ring!)
    cam_b = dict(pos=(-0.18, -3.65, 1.88), lookat=(-0.18, 0.0, 1.12), fov=43.0, res=(1150, 1150))
    cells = [
        ("lqr_after_brake", lq, 185),
        ("lqr_terminal",    lq, 260),
        ("sv_after_brake",  sv, 185),
        ("sv_terminal",     sv, 260),
    ]
    for cname, tr, idx in cells:
        print(f"[Render] Panel (b) {cname} (idx={idx}, t={tr['t'][idx]:.2f}s)...", flush=True)
        pose = [(np.array(tr["dq"][idx]), np.array(tr["R"][idx]), np.array(tr["pp"][idx]))]
        im = render_scene_frame(pose, cam_b["pos"], cam_b["lookat"], cam_b["fov"], cam_b["res"], False, False)
        Image.fromarray(im).save(out_dir / f"{cname}.png")

    meta = {
        "renderer": "Genesis 1.4.7 Rasterizer (2-light studio + shadows)",
        "trace_file": "runs/v2_full/teaser_3d_trace.json",
        "task": "whip_uturn_180deg",
        "payload_mass_kg": 0.52,
        "panel_a_cam": cam_a,
        "panel_a_strob_indices": strob_indices,
        "panel_a_strob_times_s": [float(sv["t"][i]) for i in strob_indices],
        "panel_b_cam": cam_b,
        "panel_b_indices": {"after_brake": 185, "terminal": 260},
        "panel_b_times_s": {"after_brake": float(sv["t"][185]), "terminal": float(sv["t"][260])},
    }
    (out_dir / "render_fig1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("GENESIS_FIG1_RENDERS_DONE!", flush=True)


if __name__ == "__main__":
    main()
