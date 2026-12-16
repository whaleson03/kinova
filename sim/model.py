"""MuJoCo model of the Kinova Gen3 7-DoF (no gripper), built from the Kinova URDF.

The URDF in assets/urdf is the single source of the nominal parameters: Pinocchio (identification)
and MuJoCo (simulation) both load it, so the nominal dynamics agree by construction
(tests/test_sim.py checks this).

Two variants of the same arm:
  * training model (`contacts=False`): no collisions, explicit Euler at 1 kHz, torque ("motor")
    actuators driven by our own joint controller, and a payload body on the tool flange whose
    mass / CoM / inertia are set per episode. For pouring (sim/pour.py) the payload body is the hand
    with the empty container, a second body `contents` carries what is in the container (mass and CoM
    updated every step), and sites mark the spout and the container axis.
  * check model (`contacts=True`): collision meshes plus a table plane, used only to check that
    a trajectory keeps clear of the table and of itself before it is run on the real arm.

Run `python -m sim.model --write-xml` to save both variants as MJCF in assets/mjcf/
(open them in the MuJoCo viewer to look at the scene).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = {False: ROOT / "assets/urdf/gen3_7dof.urdf", True: ROOT / "assets/urdf/gen3_7dof_vision.urdf"}

NJ = 7
JOINTS = [f"joint_{i}" for i in range(1, NJ + 1)]
LINKS = ["shoulder_link", "half_arm_1_link", "half_arm_2_link", "forearm_link",
         "spherical_wrist_1_link", "spherical_wrist_2_link", "bracelet_link"]

# Kinova "Home" pose (same as the Kortex Home position and the Menagerie keyframe).
HOME = np.array([0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633])
# Position limits of the limited joints (2, 4, 6) from the URDF; the others are continuous.
POS_LIMIT = np.array([np.inf, 2.24, np.inf, 2.57, np.inf, 2.09, np.inf])
# URDF effort limits (N m). Used for scaling only; the simulated actuators clip at TAU_CLIP.
EFFORT = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])
TAU_CLIP = np.array([105.0, 105.0, 105.0, 105.0, 52.0, 52.0, 52.0])  # Menagerie actuator force ranges
LARGE = np.array([True] * 4 + [False] * 3)  # joints 1-4 use the large actuators

# Tool flange (end_effector_link) in the bracelet_link frame, from the URDF fixed joint.
FLANGE_POS = np.array([0.0, 0.0, -0.061525])
FLANGE_QUAT = np.array([0.0, 1.0, 0.0, 0.0])  # rpy (pi, 0, 0)

# This arm has the wrist vision module (bracelet 0.5 kg instead of 0.364 kg). Set False for an arm without it.
VISION = True

DT = 0.001  # 1 kHz, the rate of the Kortex low-level (cyclic) interface


def build_spec(vision: bool = VISION, contacts: bool = False, table_z: float = 0.0) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(URDF[vision]))
    spec.modelname = "gen3_7dof" + ("_vision" if vision else "") + ("_check" if contacts else "_train")
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.compiler.fusestatic = False  # keep the payload body (it has no joint)
    # The URDF's massless end_effector_link is replaced by the "flange" site below.
    spec.delete(spec.body("end_effector_link"))

    bracelet = spec.body("bracelet_link")
    # Tool flange frame, and the payload body attached to it (mass etc. are set per episode).
    bracelet.add_site(name="flange", pos=FLANGE_POS, quat=FLANGE_QUAT, size=[0.005] * 3, rgba=[1, 0, 0, 1])
    payload = bracelet.add_body(name="payload", pos=FLANGE_POS, quat=FLANGE_QUAT)
    payload.explicitinertial = True
    payload.mass = 1e-6
    payload.ipos = [0.0, 0.0, 0.05]
    payload.inertia = [1e-9] * 3
    payload.add_site(name="payload_com", pos=[0.0, 0.0, 0.05], size=[0.01] * 3, rgba=[0, 0.6, 1, 0.6])
    # Pouring (sim/pour.py): the spout of a held container, a point on its axis, both in the flange frame
    # and set per episode. Sites carry no mass.
    payload.add_site(name="spout", pos=[0.0, 0.15, 0.15], size=[0.006] * 3, rgba=[1, 0.5, 0, 1])
    payload.add_site(name="container_top", pos=[0.0, 0.15, 0.12], size=[0.004] * 3, rgba=[1, 0.5, 0, 0.5])
    payload.add_site(name="container_bottom", pos=[0.0, -0.05, 0.12], size=[0.004] * 3, rgba=[1, 0.5, 0, 0.5])
    # Contents of a held container (rice, water): its mass and CoM change while pouring.
    contents = bracelet.add_body(name="contents", pos=FLANGE_POS, quat=FLANGE_QUAT)
    contents.explicitinertial = True
    contents.mass = 1e-9
    contents.ipos = [0.0, 0.0, 0.12]
    contents.inertia = [1e-12] * 3

    for j in JOINTS:
        spec.joint(j).armature = 0.1  # reflected rotor inertia, randomized per episode
    for j, tmax in zip(JOINTS, TAU_CLIP):
        act = spec.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [-tmax, tmax]
        # default actuator is a plain motor: force = ctrl (gear 1)

    for i, link in enumerate(LINKS):
        b = spec.body(link)
        b.add_site(name=f"{link}_com", pos=b.ipos, size=[0.004] * 3, rgba=[0, 1, 0, 0.5])

    if contacts:
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01],
                                pos=[0, 0, table_z], rgba=[0.5, 0.45, 0.4, 1])
        # Hanging payload (bag / bottle) as a sphere checked against the table; its position is set
        # from the flange position in safety.py, so it is a mocap body.
        bag = spec.worldbody.add_body(name="bag", mocap=True)
        # contype/conaffinity 2: never collides with the arm or table (bit 1), and is not dropped as a
        # visual-only geom by the URDF compiler settings.
        bag.add_geom(name="bag", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.08, 0, 0], rgba=[0, 0.6, 1, 0.4],
                     contype=2, conaffinity=2)
    else:
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # no collisions in training
    spec.add_key(name="home", qpos=HOME, ctrl=np.zeros(NJ))
    return spec


def build_model(vision: bool = VISION, contacts: bool = False, table_z: float = 0.0) -> mujoco.MjModel:
    return build_spec(vision, contacts, table_z).compile()


def ids(m: mujoco.MjModel) -> dict:
    """Ids used everywhere: link bodies, payload and contents bodies, flange and container sites."""
    return dict(
        links=np.array([m.body(n).id for n in LINKS]),
        payload=m.body("payload").id,
        contents=m.body("contents").id,
        flange=m.site("flange").id,
        spout=m.site("spout").id,
        container_top=m.site("container_top").id,
        container_bottom=m.site("container_bottom").id,
        dof=np.array([m.joint(j).dofadr[0] for j in JOINTS]),
    )


def set_payload(m: mujoco.MjModel, mass: float, com: np.ndarray, inertia: np.ndarray) -> None:
    """Payload rigidly fixed to the flange: mass (kg), CoM in the flange frame (m), diagonal inertia."""
    pid = m.body("payload").id
    m.body_mass[pid] = max(mass, 1e-9)
    m.body_ipos[pid] = com
    m.body_inertia[pid] = np.maximum(inertia, 1e-12)


def set_contents(m: mujoco.MjModel, mass: float, com: np.ndarray, radius: float = 0.03) -> None:
    """Contents of a held container: mass (kg) and CoM in the flange frame; inertia of a small sphere.
    Called every step while pouring (MuJoCo reads body masses and CoMs at each step)."""
    cid = m.body("contents").id
    m.body_mass[cid] = max(mass, 1e-9)
    m.body_ipos[cid] = com
    m.body_inertia[cid] = max(0.4 * mass * radius ** 2, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-xml", action="store_true", help="save the generated MJCF variants")
    args = ap.parse_args()
    out = ROOT / "assets/mjcf"
    for vision in (False, True):
        for contacts in (False, True):
            spec = build_spec(vision, contacts)
            m = spec.compile()
            tag = ("vision" if vision else "novision") + ("_check" if contacts else "_train")
            moving = sum(m.body_mass[m.body(n).id] for n in LINKS)
            print(f"{tag:16s} nq={m.nq} nbody={m.nbody} moving links {moving:.4f} kg, base {m.body_mass[m.body('base_link').id]:.3f} kg")
            if args.write_xml:
                out.mkdir(parents=True, exist_ok=True)
                xml = spec.to_xml()
                # mesh paths in the saved file are relative to assets/urdf
                xml = xml.replace('file="meshes/', 'file="../urdf/meshes/')
                (out / f"gen3_{tag}.xml").write_text(xml)
    if args.write_xml:
        print("wrote", out)


if __name__ == "__main__":
    main()
