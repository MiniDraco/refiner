#!/usr/bin/env python3
"""
Refiner -- turn messy 3D-generation point clouds into clean quad meshes.

The output of most image/text->3D generators (Hunyuan3D, TripoSR, Gaussian
splats, photogrammetry...) is a dense, noisy *point cloud* or a soup of tiny
triangles. That is useless for editing, sculpting, UVs, or animation. Artists
want clean, evenly-spaced, quad-dominant topology.

This tool does the whole journey:

    point cloud  ->  oriented normals  ->  watertight surface (Poisson)
                 ->  cleanup / island removal / density trim
                 ->  [tier] re-topology  ->  quads  ->  export

Two quality tiers:

  fast   Screened-Poisson surface, cleaned, then a smart tri->quad pairing.
         Quad-dominant, runs in a couple seconds. Good enough for most
         3D-gen cleanup.

  clean  Adds a curvature-adaptive *isotropic remesh* before pairing, so the
         quads are uniform and follow the surface. Slower, far nicer edge
         flow -- sculpt/subdiv ready.

Backend: pymeshlab (bundles MeshLab's Screened Poisson, isotropic remeshing
and tri->quad). Works headless, no GPU needed.

Usage:
    python refiner.py input.ply -o output.obj
    python refiner.py cloud.xyz -o out.obj --tier clean --target 20000
    python refiner.py scan.ply  -o out.obj --tier clean --depth 9 --edge 1.5

Run `python refiner.py --help` for everything.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

try:
    import pymeshlab as ml
except ImportError:  # pragma: no cover
    sys.exit(
        "pymeshlab is required.  Install it with:\n"
        "    python -m pip install pymeshlab\n"
    )


# -----------------------------------------------------------------------------
# small helpers
# -----------------------------------------------------------------------------

def _pct(v: float) -> "ml.PercentageValue":
    """MeshLab percentage parameter (of bounding-box diagonal)."""
    return ml.PercentageValue(v)


class Stopwatch:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self) -> float:
        now = time.perf_counter()
        dt = now - self.t
        self.t = now
        return dt


# -----------------------------------------------------------------------------
# the pipeline
# -----------------------------------------------------------------------------

class Refiner:
    def __init__(self, verbose: bool = True):
        self.ms = ml.MeshSet()
        self.verbose = verbose

    # -- logging ------------------------------------------------------------
    def log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _counts(self):
        m = self.ms.current_mesh()
        return m.vertex_number(), m.face_number()

    def _report(self, label: str, dt: float | None = None):
        v, f = self._counts()
        extra = f"   ({dt*1000:.0f} ms)" if dt is not None else ""
        self.log(f"  {label:<28} {v:>9,} verts  {f:>9,} faces{extra}")

    # -- io -----------------------------------------------------------------
    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.ms.load_new_mesh(path)
        v, f = self._counts()
        kind = "point cloud" if f == 0 else "mesh"
        self.log(f"\nLoaded {kind}: {os.path.basename(path)}")
        self._report("input")

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # The default writer already collapses faux-edge triangle pairs into
        # real polygon (quad) faces -- no extra flag needed.
        self.ms.save_current_mesh(path)
        self.log(f"\nSaved -> {path}")

    # -- input assessment ---------------------------------------------------
    def assess_mesh(self):
        """Topology health of an input that already has faces.

        Generator output is often a shattered, non-watertight shell (hundreds
        of disconnected islands, lots of boundary edges). Those triangles can't
        be trusted -- they must be rebuilt, not retopologised in place.
        """
        try:
            m = self.ms.get_topological_measures()
        except Exception:
            return None
        edges = max(int(m.get("edges_number", 0)), 1)
        comps = int(m.get("connected_components_number", 1))
        bedges = int(m.get("boundary_edges", 0))
        manifold = bool(m.get("is_mesh_two_manifold", True))
        broken = (comps > 10) or (bedges > 0.03 * edges) or (not manifold)
        return {"components": comps, "boundary_edges": bedges,
                "boundary_frac": bedges / edges, "two_manifold": manifold,
                "broken": broken}

    # -- stages -------------------------------------------------------------
    def estimate_normals(self, knn: int = 16, smooth: int = 2,
                         flip: bool = False, viewpos=(0.0, 0.0, 0.0)):
        """Per-point normals + orientation. Required by Poisson."""
        import numpy as np
        sw = Stopwatch()
        self.ms.compute_normal_for_point_clouds(
            k=knn, smoothiter=smooth, flipflag=flip,
            viewpos=np.array(viewpos, dtype="float64"),
        )
        self._report("normals", sw.lap())

    def clean_cloud(self, knearest: int = 32, prop: float = 0.85):
        """Drop statistical outlier points before reconstruction."""
        sw = Stopwatch()
        try:
            self.ms.compute_selection_point_cloud_outliers(
                propthreshold=prop, knearest=knearest)
            self.ms.meshing_remove_selected_vertices()
            self._report("outliers removed", sw.lap())
        except Exception as e:  # filter unavailable on some builds
            self.log(f"  (skipped outlier removal: {e})")

    def reconstruct(self, depth: int = 8, samples: float = 1.5,
                    pointweight: float = 4.0, preclean: bool = True):
        """Screened Poisson -> watertight triangle surface."""
        sw = Stopwatch()
        self.ms.generate_surface_reconstruction_screened_poisson(
            depth=depth, fulldepth=min(5, depth),
            samplespernode=samples, pointweight=pointweight,
            iters=8, preclean=preclean,
        )
        self._report(f"poisson (depth {depth})", sw.lap())

    def trim_density(self, percentile: float = 0.0):
        """
        Poisson balloons into empty space where it had no samples. Those
        vertices carry a low 'quality' (sample density). Cutting the lowest
        `percentile`% away undoes the over-extrapolation -- BUT it opens a
        boundary in the mesh, and MeshLab's tri->quad pairing collapses to
        near-zero quads on open boundaries. So this is OFF by default and is
        only useful when you want a trimmed *triangle* result (e.g. partial
        scans). For closed 3D-gen clouds, leave it off.
        """
        if percentile <= 0:
            return
        try:
            import numpy as np
            q = self.ms.current_mesh().vertex_scalar_array()
            if q is None or len(q) == 0 or float(np.ptp(q)) == 0.0:
                return
            thr = float(np.percentile(q, percentile))
            sw = Stopwatch()
            self.ms.compute_selection_by_condition_per_vertex(
                condselect=f"(q < {thr:.6g})")
            self.ms.meshing_remove_selected_vertices()
            self.ms.set_selection_none()
            self.log("  note: density trim opens the mesh -> expect few quads")
            self._report(f"density trim (<{percentile:g}%)", sw.lap())
        except Exception as e:
            self.log(f"  (skipped density trim: {e})")

    def cleanup(self, min_island_faces: int = 50):
        """Remove duplicates, degenerate faces, and small floating islands."""
        sw = Stopwatch()
        self.ms.meshing_remove_duplicate_vertices()
        self.ms.meshing_remove_duplicate_faces()
        self.ms.meshing_remove_null_faces()
        self.ms.meshing_remove_unreferenced_vertices()
        try:
            self.ms.meshing_remove_connected_component_by_face_number(
                mincomponentsize=min_island_faces, removeunref=True)
        except Exception:
            pass
        self._report("cleanup", sw.lap())

    def keep_main_body(self, ratio: float = 0.2):
        """Drop every connected component smaller than `ratio` x the largest.

        Scale-independent speck removal: after a rebuild the object should be
        one shell, so stray Poisson/remesh fragments just go.
        """
        try:
            sw = Stopwatch()
            self.ms.compute_selection_by_small_disconnected_components_per_face(
                nbfaceratio=ratio, nonclosedonly=False)
            self.ms.meshing_remove_selected_faces()
            self.ms.meshing_remove_unreferenced_vertices()
            self.ms.set_selection_none()
            self._report(f"keep main body (>{ratio:g}x)", sw.lap())
        except Exception as e:
            self.log(f"  (skipped keep-main-body: {e})")

    def decimate(self, target_faces: int):
        """Quadric edge-collapse down to a poly budget (pre-quad)."""
        if not target_faces or target_faces <= 0:
            return
        _, f = self._counts()
        if f <= target_faces:
            return
        sw = Stopwatch()
        self.ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target_faces),
            qualitythr=0.4, preservenormal=True,
            optimalplacement=True, planarquadric=True, autoclean=True,
        )
        self._report(f"decimate -> {target_faces:,}", sw.lap())

    def remesh(self, edge_pct: float = 1.5, iters: int = 6,
               adaptive: bool = True):
        """Curvature-adaptive isotropic remesh: uniform, well-shaped tris."""
        sw = Stopwatch()
        self.ms.meshing_isotropic_explicit_remeshing(
            iterations=iters, adaptive=adaptive,
            targetlen=_pct(edge_pct), featuredeg=30.0,
            checksurfdist=True, maxsurfdist=_pct(edge_pct * 2),
        )
        self._report(f"isotropic remesh ({edge_pct:g}%)", sw.lap())

    def smooth(self, iterations: int = 0):
        """Taubin (low-pass) smoothing -- kills the high-frequency noise that
        generators bake in, WITHOUT shrinking the model like plain Laplacian."""
        if iterations <= 0:
            return
        sw = Stopwatch()
        self.ms.apply_coord_taubin_smoothing(
            lambda_=0.5, mu=-0.53, stepsmoothnum=int(iterations))
        self._report(f"taubin smooth ({iterations}x)", sw.lap())

    def to_quads(self, method: str = "smart"):
        """Pair triangles into quads. -> quad-dominant polygon mesh."""
        sw = Stopwatch()
        if method == "smart":
            self.ms.meshing_tri_to_quad_by_smart_triangle_pairing()
        elif method == "subdiv":
            self.ms.meshing_tri_to_quad_by_4_8_subdivision()
        else:
            self.ms.meshing_tri_to_quad_dominant(level="Fewest triangles")
        self._report(f"tri->quad ({method})", sw.lap())

    # -- quality report -----------------------------------------------------
    @staticmethod
    def face_arity(path: str):
        """Honest face-type tally from the written file (quads vs tris vs ngons)."""
        quads = tris = ngons = 0
        try:
            with open(path) as f:
                for line in f:
                    if line.startswith("f "):
                        n = len(line.split()) - 1
                        if n == 3:
                            tris += 1
                        elif n == 4:
                            quads += 1
                        elif n > 4:
                            ngons += 1
        except OSError:
            return None
        total = quads + tris + ngons
        if total == 0:
            return None
        return {"quads": quads, "tris": tris, "ngons": ngons, "total": total}


# -----------------------------------------------------------------------------
# orchestration
# -----------------------------------------------------------------------------

def refine(args) -> Refiner:
    r = Refiner(verbose=not args.quiet)
    r.load(args.input)

    _, faces = r._counts()
    is_cloud = faces == 0
    rebuild = args.force_reconstruct

    # An input with faces might still be junk. Inspect it; if it's a shattered
    # shell, rebuild the surface instead of trusting the triangles.
    if not is_cloud and not rebuild and not args.trust_mesh:
        health = r.assess_mesh()
        if health and health["broken"]:
            r.log(f"  input mesh is BROKEN: {health['components']:,} islands, "
                  f"{health['boundary_frac']*100:.0f}% boundary edges, "
                  f"manifold={health['two_manifold']}")
            r.log("  -> rebuilding a watertight surface from its points "
                  "(use --trust-mesh to retopo the triangles as-is)")
            rebuild = True

    need_normals = is_cloud or rebuild or args.force_normals
    if need_normals:
        r.estimate_normals(knn=args.knn, smooth=args.normal_smooth,
                           flip=args.flip)
        if not args.no_outlier_removal:
            r.clean_cloud()

    if is_cloud or rebuild:
        r.reconstruct(depth=args.depth, pointweight=args.point_weight)
        r.trim_density(args.density_trim)
        # denoise the raw Poisson surface (generators bake in a lot of noise)
        r.smooth(args.smooth)

    r.cleanup(min_island_faces=args.min_island)
    # After a rebuild the object should be a single shell -- cull stray specks.
    if (is_cloud or rebuild) and not args.keep_islands:
        r.keep_main_body(ratio=args.body_ratio)

    # Smart tri->quad pairing is ~quadratic; an unbounded 200k-face Poisson
    # mesh would take minutes. Pick a tier-appropriate budget unless the user
    # set one. --target 0 disables (keep full resolution, accept slow pairing).
    target = args.target
    if target < 0:
        target = 60000 if args.tier == "fast" else 20000
    if target > 0:
        r.decimate(target)

    if args.tier == "clean":
        r.remesh(edge_pct=args.edge, iters=args.remesh_iters,
                 adaptive=not args.uniform)
        # final low-pass to clean the silhouette after re-tessellation
        r.smooth(args.smooth)
        # remesh may re-introduce islands at thin features
        r.cleanup(min_island_faces=args.min_island)
        if (is_cloud or rebuild) and not args.keep_islands:
            r.keep_main_body(ratio=args.body_ratio)

    r.to_quads(method=args.pairing)

    r.save(args.output)

    a = r.face_arity(args.output)
    if a:
        ratio = 100.0 * a["quads"] / a["total"]
        ng = f", {a['ngons']:,} ngons" if a["ngons"] else ""
        r.log(f"\nDone. Output: {a['total']:,} faces  "
              f"({a['quads']:,} quads / {a['tris']:,} tris{ng})")
        r.log(f"Quad ratio: {ratio:.1f}%")
    else:
        v, f = r._counts()
        r.log(f"\nDone. Output: {v:,} vertices, {f:,} faces.")
    return r


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="refiner",
        description="Convert noisy 3D-gen point clouds into clean quad meshes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", help="input point cloud / mesh "
                   "(.ply .obj .xyz .stl .off ...)")
    p.add_argument("-o", "--output", required=True,
                   help="output mesh path (.obj keeps quads)")
    p.add_argument("--tier", choices=["fast", "clean"], default="fast",
                   help="fast = tri->quad pairing; "
                        "clean = adaptive remesh first (nicer flow)")

    g = p.add_argument_group("reconstruction")
    g.add_argument("--depth", type=int, default=8,
                   help="Poisson octree depth (8 = balanced, 9-10 = detailed)")
    g.add_argument("--point-weight", type=float, default=4.0,
                   help="Poisson interpolation weight (higher = hug points)")
    g.add_argument("--density-trim", type=float, default=0.0,
                   help="cut lowest N%% density verts (partial scans only; "
                        "opens the mesh and kills quad pairing). 0=off")
    g.add_argument("--knn", type=int, default=16,
                   help="neighbors for normal estimation")
    g.add_argument("--normal-smooth", type=int, default=2,
                   help="normal smoothing iterations")
    g.add_argument("--flip", action="store_true",
                   help="flip estimated normals if surface is inside-out")
    g.add_argument("--no-outlier-removal", action="store_true",
                   help="keep statistical outlier points")

    g = p.add_argument_group("retopology")
    g.add_argument("--target", type=int, default=-1,
                   help="triangle budget before quadding "
                        "(-1=auto per tier, 0=keep full res, N=exact)")
    g.add_argument("--edge", type=float, default=1.0,
                   help="[clean] remesh edge length, %% of bbox diagonal "
                        "(lower = denser/smoother silhouette)")
    g.add_argument("--smooth", type=int, default=3,
                   help="Taubin smoothing iterations to denoise generator "
                        "noise (0=off; raise for very noisy input)")
    g.add_argument("--remesh-iters", type=int, default=6,
                   help="[clean] remesh iterations")
    g.add_argument("--uniform", action="store_true",
                   help="[clean] uniform edges instead of curvature-adaptive")
    g.add_argument("--pairing", choices=["smart", "dominant", "subdiv"],
                   default="smart", help="triangle->quad strategy")
    g.add_argument("--min-island", type=int, default=50,
                   help="drop disconnected components smaller than N faces")
    g.add_argument("--body-ratio", type=float, default=0.2,
                   help="on rebuild, drop components < this fraction of the "
                        "largest (scale-independent speck removal)")
    g.add_argument("--keep-islands", action="store_true",
                   help="keep all components (don't reduce to the main body)")

    g = p.add_argument_group("misc")
    g.add_argument("--force-normals", action="store_true",
                   help="recompute normals even if input is a mesh")
    g.add_argument("--force-reconstruct", action="store_true",
                   help="always rebuild the surface, even for a clean mesh")
    g.add_argument("--trust-mesh", action="store_true",
                   help="retopo input triangles as-is; skip the broken-shell "
                        "check that would otherwise auto-rebuild")
    g.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    sw = Stopwatch()
    try:
        refine(args)
    except FileNotFoundError as e:
        sys.exit(f"error: input not found: {e}")
    except Exception as e:
        sys.exit(f"error: {e}")
    if not args.quiet:
        print(f"Total: {sw.lap():.2f} s")


if __name__ == "__main__":
    main()
