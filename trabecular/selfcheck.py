"""
trabecular.selfcheck
====================
Known-answer checks that a user can run from the app to confirm the
installation computes correctly. Each check has an exact or analytical
answer and takes a second or two; together about 10-20 s.

    from trabecular.selfcheck import run_all
    for r in run_all():
        print(r["name"], r["passed"], r["got"], r["expected"])

The same cases (and many more) are in the automated test suite; these are
the ones that can be run quickly on the machine serving the app.
"""
from __future__ import annotations

import time

import numpy as np

E, NU, STRAIN, VOX = 10_000.0, 0.3, 0.01, 0.039


def _check(name, what, expected, got, ok, unit=""):
    return {"name": name, "what": what, "expected": expected, "got": got,
            "passed": bool(ok), "unit": unit}


def fe_solid_block_voxel():
    from trabecular.fe.coupling import run_fe_analysis
    fe = run_fe_analysis(np.ones((8, 6, 6), np.uint8), VOX, E_bone=E, nu=NU,
                         applied_strain=STRAIN, verbose=False)
    got = float(fe["apparent_modulus"])
    return _check("Voxel FE: solid block in compression",
                  "Apparent modulus of a solid block with frictionless ends equals the material modulus.",
                  f"{E:.0f}", f"{got:.1f}", abs(got / E - 1) < 1e-6, "MPa")


def fe_springs_in_series():
    from trabecular.fe.coupling import run_fe_analysis
    m = np.ones((12, 4, 4), np.uint8)
    gray = np.full(m.shape, 100.0)
    gray[6:] = 50.0
    mean = gray.mean()
    e1, e2 = E * (100 / mean) ** 2, E * (50 / mean) ** 2
    series = 2.0 / (1 / e1 + 1 / e2)
    fe = run_fe_analysis(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, grayscale=gray,
                         verbose=False)
    got = float(fe["apparent_modulus"])
    return _check("Voxel FE: two materials in series",
                  "A column of two layers with different moduli behaves like two springs in series.",
                  f"{series:.0f}", f"{got:.0f}", abs(got / series - 1) < 0.02, "MPa")


def fe_torque_voxel():
    from trabecular.fe.coupling import run_fe_analysis
    fe = run_fe_analysis(np.ones((30, 6, 6), np.uint8), VOX, load_type="torque", E_bone=E,
                         nu=NU, applied_strain=STRAIN, verbose=False)
    g = E / (2 * (1 + NU))
    ratio = float(fe["apparent_shear_modulus"]) / g
    return _check("Voxel FE: torsion of a solid column",
                  "Apparent shear modulus from the reaction torque is close to E / 2(1 + ν) "
                  "(slightly above, because the ends are held flat).",
                  f"{g:.0f} (ratio 1.00-1.05)", f"{g * ratio:.0f} (ratio {ratio:.3f})",
                  1.0 < ratio < 1.05, "MPa")


def fe_solid_column_tet():
    from trabecular.fe.solver import run_techmesh_analysis
    fe = run_techmesh_analysis(np.ones((24, 5, 5), np.uint8), VOX, E_bone=E, nu=NU,
                               applied_strain=STRAIN, verbose=False)
    got = float(fe["apparent_modulus"])
    ezz = float(np.mean(fe["strain_field"]["eps_zz"]))
    ok = E <= got <= 1.05 * E and abs(ezz / -STRAIN - 1) < 1e-6
    return _check("Tetrahedral FE: solid column in compression",
                  "Clamped ends make a column slightly stiffer than the material (0-5%); the "
                  "mean axial strain equals the applied strain.",
                  f"{E:.0f}-{1.05 * E:.0f}; mean εzz {-STRAIN}", f"{got:.0f}; mean εzz {ezz:.6f}", ok,
                  "MPa")


def _speckle(shape=(40, 48, 48), seed=1):
    from scipy.ndimage import gaussian_filter
    v = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 1.2)
    return ((v - v.min()) / np.ptp(v) * 200).astype(np.float32)


def dvc_translation():
    from trabecular import dvc_workflow as W
    ref = _speckle()
    u = W.imposed_field("translation", ref.shape, translation=(0.4, 1.3, -2.2))
    r = W.analyse(ref, W.deform(ref, u), block=16, step=8, u_true=u)["summary"]
    return _check("DVC: known translation",
                  "A sub-voxel rigid shift (0.4, 1.3, -2.2 voxels) is recovered.",
                  "error < 0.05 voxel", f"{r['rmse_vox']:.4f} voxel", r["rmse_vox"] < 0.05)


def dvc_strain():
    from trabecular import dvc_workflow as W
    ref = _speckle()
    e = -0.01
    u = W.imposed_field("uniform_strain", ref.shape, axis=2, strain=e)
    r = W.analyse(ref, W.deform(ref, u), block=16, step=8)["summary"]
    expected = e / (1 - e)
    got = r["mean_exx"]
    return _check("DVC: uniform strain",
                  "A 1% compression is measured (as e / (1 - e) on the reference).",
                  f"{expected * 100:.3f}%", f"{got * 100:.3f}%", abs(got - expected) < 0.0005)


def thickness_plate():
    from trabecular.fe.measurements import local_thickness_map
    plate = np.zeros((24, 40, 40), bool)
    plate[:, :, 15:21] = True
    lt = local_thickness_map(plate)[plate]
    return _check("Morphometry: plate thickness",
                  "Sphere-fitting thickness of a 6-voxel plate.",
                  "6.00 voxels", f"{lt.mean():.2f} voxels", np.allclose(lt, 6.0))


def generator_bvtv():
    from trabecular.fe.coupling import generate_bone_volume
    v = generate_bone_volume(nx=48, ny=48, nz=48, target_bvtv=0.30, seed=5, close_iters=1,
                             verbose=False, measure=False)
    got = float(np.asarray(v["bone_mask"]).astype(bool).mean())
    return _check("Generator: BV/TV target",
                  "The generator meets its BV/TV target.",
                  "0.300 ± 0.010", f"{got:.3f}", abs(got - 0.30) < 0.01)


CHECKS = (fe_solid_block_voxel, fe_springs_in_series, fe_torque_voxel, fe_solid_column_tet,
          dvc_translation, dvc_strain, thickness_plate, generator_bvtv)


def run_all(progress=None) -> list:
    """Run every check; a check that raises counts as failed."""
    out = []
    for i, fn in enumerate(CHECKS):
        t0 = time.perf_counter()
        try:
            r = fn()
        except Exception as exc:                    # noqa: BLE001
            r = _check(fn.__name__, "", "", f"error: {exc}", False)
        r["seconds"] = round(time.perf_counter() - t0, 2)
        out.append(r)
        if progress:
            progress(i + 1, len(CHECKS))
    return out
