"""Build ``assets/g1d/g1d_wuji_glove.xml``, the G1-D the simulation platform deploys
(asset library ``Assets/Robots/g1d_wuji_hand2_1_with_glove``, release 121) as one
training model, from ``g1d.xml`` and the platform's ``robot.urdf`` and meshes.

The platform's robot is our G1-D (every link's mass, center of mass and joint origin
the same) with the Wuji Hand 2.1 in gloves on a 13 mm bridge flange. The model keeps
``g1d.xml``'s planar chassis, coupled lift slides and collision spheres, and takes
from the platform:

* every joint's range (the shoulders and elbows ``g1d.xml`` narrowed for retargeting);
* each hand, fingers at their zero (straight, open) pose, as one rigid body in the palm
  link: its lumped inertia (``WUJI_GLOVE_HANDS``), collision geoms fitted to its meshes
  (a box on the palm, a capsule along each finger), and the meshes as visual geoms;
* every link's visual meshes, flattened into one directory (``--mesh-dir``'s names),
  which do not ship: training drops them (``load_spec``), a viewer reads them.

  uv run python -m supermimic.g1d.build_wuji_glove_xml --asset-dir <platform asset dir>
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import tyro

from supermimic.g1d import constants as C
from supermimic.g1d.robot import WUJI_GLOVE_HANDS

OUT = C.G1D_WUJI_GLOVE_XML
HEADER = """
  The platform's G1-D with gloved Wuji Hand 2.1 hands (asset library
  Assets/Robots/g1d_wuji_hand2_1_with_glove, release 121), written by
  supermimic.g1d.build_wuji_glove_xml from g1d.xml and that robot.urdf: g1d.xml's
  chassis, lift and collision spheres; the platform's joint ranges; each hand rigid
  (fingers straight) in its palm link, with the hand's lumped inertia, a collision box
  on the palm and a collision capsule along each finger. Visual meshes are the
  platform's.
"""


def _quat_rpy(rpy: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_euler2Quat(q, rpy, "XYZ")
  return q


def _fmt(v) -> str:
  return " ".join(f"{x:.6g}" for x in np.asarray(v, dtype=float))


def _origin(el) -> tuple[np.ndarray, np.ndarray]:
  o = el.find("origin")
  xyz = np.array(
    [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
  )
  rpy = np.array(
    [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
  )
  return xyz, _quat_rpy(rpy)


def _compose(p1, q1, p2, q2):
  p = np.zeros(3)
  mujoco.mju_rotVecQuat(p, p2, q1)
  q = np.zeros(4)
  mujoco.mju_mulQuat(q, q1, q2)
  return p1 + p, q


class _Urdf:
  def __init__(self, path: Path):
    root = ET.parse(path).getroot()
    self.links = {link.get("name"): link for link in root.iter("link")}
    self.children: dict[str, list] = {}
    self.joints = {}
    for j in root.iter("joint"):
      parent, child = j.find("parent").get("link"), j.find("child").get("link")
      self.children.setdefault(parent, []).append((child, *_origin(j)))
      self.joints[j.get("name")] = j

  def visuals(self, link: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """``(mesh file, pos, quat)`` of the link's visual meshes in its frame."""
    out = []
    for v in self.links[link].findall("visual"):
      mesh = v.find("geometry/mesh")
      if mesh is not None:
        out.append((mesh.get("filename"), *_origin(v)))
    return out

  def subtree(self, link: str):
    """``(link, pos, quat)`` of every link below ``link``, in its frame, joints at 0."""
    out = []

    def walk(name, p, q):
      for child, xyz, quat in self.children.get(name, []):
        cp, cq = _compose(p, q, xyz, quat)
        out.append((child, cp, cq))
        walk(child, cp, cq)

    walk(link, np.zeros(3), np.array([1.0, 0, 0, 0]))
    return out


FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


def _part(link: str) -> str:
  """The hand part a link of the platform's hand belongs to: a finger's links from
  its knuckle out, the palm the rest (its covers, those over the knuckles too)."""
  if "palm_cover" in link or link.endswith("proximal_cover"):
    return "palm"
  return next((f for f in FINGERS if f in link), "palm")


def _hand_points(urdf_path: Path, side: str) -> dict[str, np.ndarray]:
  """The vertices of the hand's meshes below the wrist yaw link (fingers at 0), in
  its frame, by ``_part``; the bridge flange and mount are left to the wrist's
  spheres."""
  text = urdf_path.read_text()
  text = re.sub(
    r"(<robot[^>]*>)",
    r'\1<mujoco><compiler strippath="false" discardvisual="false" fusestatic="false"/></mujoco>',
    text,
    count=1,
  )
  tmp = urdf_path.with_name("_mj_" + urdf_path.name)
  tmp.write_text(text)
  try:
    m = mujoco.MjModel.from_xml_path(str(tmp))
  finally:
    tmp.unlink()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  wrist = m.body(f"{side}_wrist_yaw_link").id
  rot, origin = d.xmat[wrist].reshape(3, 3), d.xpos[wrist]
  parts: dict[str, list[np.ndarray]] = {}
  for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    body, below = m.geom_bodyid[g], False
    b = body
    while b != 0:
      b = m.body_parentid[b]
      below |= b == wrist
    name = m.body(body).name
    if not below or "flange" in name or name.endswith("mount"):
      continue
    mid = m.geom_dataid[g]
    vert = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    world = d.geom_xpos[g] + vert @ d.geom_xmat[g].reshape(3, 3).T
    parts.setdefault(_part(name), []).append((world - origin) @ rot)
  return {k: np.concatenate(v) for k, v in parts.items()}


def _capsule(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
  """``(from, to, radius)`` of a capsule along ``points``' principal axis, from end to
  end, holding all but the farthest 1% from it (the joint knobs that stick out of
  the glove, which a capsule holding them would make 2-3 mm thicker all along)."""
  center = points.mean(0)
  axis = np.linalg.svd(points - center, full_matrices=False)[2][0]
  t = (points - center) @ axis
  off_axis = np.linalg.norm(points - center - np.outer(t, axis), axis=1)
  radius = float(np.percentile(off_axis, 99))
  lo, hi = t.min() + radius, t.max() - radius
  return center + lo * axis, center + hi * axis, radius


def main(asset_dir: Path, out: Path = OUT, mesh_dir: Path | None = None) -> None:
  """``asset_dir``: the platform's ``g1d_wuji_hand2_1_with_glove`` (``robot.urdf`` and
  ``meshes/``). ``mesh_dir``: copy its meshes there under the names the model uses
  (for viewing)."""
  urdf_path = asset_dir / "robot.urdf"
  urdf = _Urdf(urdf_path)
  tree = ET.parse(C.G1D_XML)
  root = tree.getroot()
  root.set("model", "g1d_wuji_glove")
  root.insert(0, ET.Comment(HEADER))  # in place of g1d.xml's, which ET drops
  bodies = {b.get("name"): b for b in root.iter("body")}

  # Joint ranges: the platform's.
  for j in root.iter("joint"):
    uj = urdf.joints.get(j.get("name"))
    limit = None if uj is None else uj.find("limit")
    if limit is not None and j.get("range") is not None:
      j.set("range", f"{float(limit.get('lower')):.6g} {float(limit.get('upper')):.6g}")

  # The platform's link frames are ours: check before taking its meshes.
  for name in bodies:
    for child, xyz, quat in urdf.children.get(name, []):
      if child in bodies and not child.endswith("hand_palm_link"):
        pos = np.array([float(v) for v in bodies[child].get("pos").split()])
        q = np.array([float(v) for v in bodies[child].get("quat", "1 0 0 0").split()])
        if (
          np.abs(pos - xyz).max() > 1e-5 or 1 - abs(q @ quat) / np.linalg.norm(q) > 1e-8
        ):
          raise ValueError(
            f"{child}: g1d.xml at {pos} {q}, the platform at {xyz} {quat}"
          )

  # Visual meshes: the platform's, under their file names.
  asset = root.find("asset")
  for m in list(asset):
    asset.remove(m)
  files: dict[str, str] = {}

  def mesh(file: str) -> str:
    base = Path(file).name
    if files.setdefault(base, file) != file:
      raise ValueError(f"two platform meshes named {base}")
    return Path(base).stem

  def add_visual(body, file, pos, quat):
    ET.SubElement(
      body,
      "geom",
      {
        "class": "visual",
        "pos": _fmt(pos),
        "quat": _fmt(quat),
        "type": "mesh",
        "mesh": mesh(file),
      },
    )

  def insert_visuals(body, visuals):
    """Before the body's first collision geom, where its own visual geom was."""
    kids = list(body)
    at = next(
      (i for i, k in enumerate(kids) if k.get("class") == "collision"), len(kids)
    )
    for v in reversed(visuals):
      body.remove(v)
      body.insert(at, v)

  for name, body in bodies.items():
    for g in [g for g in body.findall("geom") if g.get("class") == "visual"]:
      body.remove(g)
    platform = {"RIght_Wheel_Link": "Right_Wheel_Link"}.get(name, name)
    if platform in urdf.links and not name.endswith("hand_palm_link"):
      before = len(body)
      for file, pos, quat in urdf.visuals(platform):
        add_visual(body, file, pos, quat)
      insert_visuals(body, list(body)[before:])

  # Hands.
  for side in ("left", "right"):
    palm = bodies[f"{side}_hand_palm_link"]
    for child in [c for c in palm if c.tag == "body"]:
      palm.remove(child)
    palm_pos = np.array([float(v) for v in palm.get("pos").split()])
    inertial = WUJI_GLOVE_HANDS[side]
    el = palm.find("inertial")
    el.attrib.clear()
    el.set("pos", _fmt(inertial["ipos"]))
    el.set("quat", _fmt(inertial["iquat"]))
    el.set("mass", f"{inertial['mass']:.6g}")
    el.set("diaginertia", _fmt(inertial["inertia"]))
    before = len(palm)
    wrist = f"{side}_wrist_yaw_link"
    for link, lp, lq in urdf.subtree(wrist):
      for file, vp, vq in urdf.visuals(link):
        p, q = _compose(lp - palm_pos, lq, vp, vq)
        add_visual(palm, file, p, q)
    visuals = list(palm)[before:]
    points = {k: v - palm_pos for k, v in _hand_points(urdf_path, side).items()}
    # The middle 90% of the palm's vertices along each axis: the palm without the
    # thumb's root (the thumb's capsule) or the covers' rims.
    lo, hi = np.percentile(points["palm"], [5, 95], axis=0)
    geoms = [
      {"pos": _fmt((lo + hi) / 2), "quat": "1 0 0 0", "type": "box"}
      | {"size": _fmt((hi - lo) / 2)}
    ]
    for finger in FINGERS:
      start, end, radius = _capsule(points[finger])
      geoms.append(
        {"type": "capsule", "fromto": _fmt([*start, *end]), "size": f"{radius:.6g}"}
      )
    for i, geom in enumerate(geoms):
      name = f"{side}_hand_palm_link_col_{i}"
      ET.SubElement(palm, "geom", {"class": "collision", "name": name, **geom})
    insert_visuals(palm, visuals)
  for f in sorted(files, key=str.lower):
    ET.SubElement(asset, "mesh", {"name": Path(f).stem, "file": f})

  ET.indent(tree, space="  ")
  out.write_text(ET.tostring(root, encoding="unicode") + "\n")
  print(f"wrote {out}: {len(files)} visual meshes")
  if mesh_dir is not None:
    import shutil

    mesh_dir.mkdir(parents=True, exist_ok=True)
    for base, file in files.items():
      shutil.copy(asset_dir / file, mesh_dir / base)
    print(f"copied them to {mesh_dir}")


if __name__ == "__main__":
  tyro.cli(main)
