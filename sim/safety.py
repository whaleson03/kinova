"""Collision check of joint trajectories against the table and the arm itself, before the real arm runs them.

Uses the URDF collision meshes (MuJoCo convex hulls, which are slightly larger than the real links, so the
check errs on the safe side), a table plane at the robot base height (or --table-z), and optionally a
hanging payload modelled as a sphere below the flange. It cannot see anything else around the arm:
keep the workspace clear.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim.model import VISION, LINKS, build_model, ids


class Checker:
    def __init__(self, vision=VISION, table_z=0.0, bag=True, table_margin=0.05, self_margin=0.01,
                 min_flange_z=0.15, bag_drop=0.13, bag_margin=0.02):
        self.m = build_model(vision=vision, contacts=True, table_z=table_z)
        self.d = mujoco.MjData(self.m)
        self.bag, self.bag_drop, self.bag_margin = bag, bag_drop, bag_margin
        self.table_margin, self.self_margin, self.min_flange_z = table_margin, self_margin, min_flange_z
        self.table_z = table_z
        m = self.m
        self.flange = ids(m)["flange"]
        self.table = m.geom("table").id
        self.bag_geom = m.geom("bag").id
        self.bag_mocap = m.body_mocapid[m.body("bag").id]
        self.bag_r = m.geom_size[self.bag_geom, 0]
        order = ["base_link"] + LINKS
        body_geoms = {n: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(n).id] for n in order}
        # links that can reach the table (not the base or the shoulder)
        self.table_geoms = [g for n in order[2:] for g in body_geoms[n]]
        # self-collision pairs: links at least 3 apart in the chain
        self.self_pairs = [(g1, g2) for i, n1 in enumerate(order) for n2 in order[i + 3:]
                           for g1 in body_geoms[n1] for g2 in body_geoms[n2]]

    def check(self, qs: np.ndarray) -> dict:
        m, d = self.m, self.d
        fromto = np.zeros(6)
        dmax = 1.0
        min_table, min_self, min_fz, min_bag = np.inf, np.inf, np.inf, np.inf
        for q in qs:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            fz = d.site_xpos[self.flange, 2] - self.table_z
            min_fz = min(min_fz, fz)
            if self.bag:
                d.mocap_pos[self.bag_mocap] = d.site_xpos[self.flange] - np.array([0, 0, self.bag_drop])
                min_bag = min(min_bag, d.mocap_pos[self.bag_mocap, 2] - self.table_z - self.bag_r)
            for g in self.table_geoms:
                min_table = min(min_table, mujoco.mj_geomDistance(m, d, g, self.table, dmax, fromto))
            for g1, g2 in self.self_pairs:
                min_self = min(min_self, mujoco.mj_geomDistance(m, d, g1, g2, dmax, fromto))
        ok = (min_table >= self.table_margin and min_self >= self.self_margin and min_fz >= self.min_flange_z
              and (not self.bag or min_bag >= self.bag_margin))
        return dict(ok=bool(ok), min_table_dist=float(min_table), min_self_dist=float(min_self),
                    min_flange_z=float(min_fz), min_bag_clearance=float(min_bag) if self.bag else None)
