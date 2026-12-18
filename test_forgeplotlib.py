"""CPU-only tests for ForgePlotLib (rasterizer, axes, geometry, flow, .forge exporter)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from forgeplotlib import (
    FieldFrame, FieldSpec, Grid2D, encode_png, load_cartoon_checkpoint, make_view, quantize,
    read_forge, render_field, sample, write_forge,
)

RUN = Path(__file__).resolve().parent / "runs" / "cartoon_boundary_v2"


def synthetic_frame(n_rho: int = 16, n_z: int = 24) -> FieldFrame:
    grid = Grid2D((n_rho, n_z), (0.0, -1.5), (1.5 / n_rho, 3.0 / n_z), ("rho", "z"), 0.0)
    rho, z = np.meshgrid(grid.centres(0), grid.centres(1))
    fields = {"even": 1.0 + rho ** 2 + z, "odd": rho * (1.0 + z ** 2)}
    specs = {"even": FieldSpec("even", "even"), "odd": FieldSpec("odd", "odd", parity=-1.0, norm="diverging")}
    return FieldFrame(grid, fields, specs, time=0.25, step=5, title="synthetic")


class SamplingTests(unittest.TestCase):
    def test_mirrored_view_obeys_parity(self) -> None:
        frame = synthetic_frame()
        view = make_view(frame.grid, "mirrored", width=64)
        for key, parity in (("even", 1.0), ("odd", -1.0)):
            values, inside = sample(frame.fields[key], frame.grid, parity, view)
            self.assertTrue(inside.all())
            np.testing.assert_allclose(values[:, ::-1], parity * values, atol=1e-12)

    def test_bilinear_is_exact_on_linear_fields_and_cell_centres(self) -> None:
        frame = synthetic_frame()
        view = make_view(frame.grid, "meridian", width=frame.grid.shape[0], height=frame.grid.shape[1])  # pixel = cell
        values, _ = sample(frame.fields["even"], frame.grid, 1.0, view)
        np.testing.assert_allclose(values, frame.fields["even"][::-1], atol=1e-12)

    def test_outside_window_is_transparent(self) -> None:
        frame = synthetic_frame()
        view = make_view(frame.grid, "meridian", width=40, window=(0.0, 3.0, -1.5, 1.5))
        raster = render_field(frame, "even", view)
        self.assertTrue((raster.rgba[:, 30:, 3] == 0).all())
        self.assertTrue((raster.rgba[:, :15, 3] == 1).all())

    def test_view_size_is_a_free_choice(self) -> None:
        frame = synthetic_frame()
        self.assertEqual((make_view(frame.grid, "mirrored", height=1080).width), 1080)
        self.assertEqual((make_view(frame.grid, "meridian", height=1080).width), 540)
        self.assertEqual(make_view(frame.grid, "meridian", width=300, height=200).height, 200)


class PngTests(unittest.TestCase):
    def test_roundtrip_8_and_16_bit(self) -> None:
        from PIL import Image
        rng = np.random.default_rng(1)
        rgba = rng.random((7, 11, 4))
        for bits in (8, 16):
            pixels = quantize(rgba, bits, dither=False)
            image = Image.open(io.BytesIO(encode_png(pixels)))
            self.assertEqual(image.size, (11, 7))
            expected = pixels if bits == 8 else (pixels.astype(np.uint16) >> 8)  # PIL reduces 16-bit RGBA to 8
            np.testing.assert_array_equal(np.asarray(image.convert("RGBA")), expected)

    def test_16_bit_png_bytes_are_big_endian_samples(self) -> None:
        rgba = np.zeros((1, 1, 4)); rgba[0, 0] = (1.0, 0.5, 0.0, 1.0)
        png = encode_png(quantize(rgba, 16))
        import zlib
        idat = png[png.index(b"IDAT") + 4:]
        raw = zlib.decompressobj().decompress(idat)
        self.assertEqual(raw[1:9], bytes([0xFF, 0xFF, 0x80, 0x00, 0x00, 0x00, 0xFF, 0xFF]))


class ForgeTests(unittest.TestCase):
    def test_archive_meets_canvas_rules_and_round_trips(self) -> None:
        frames = [synthetic_frame(), synthetic_frame()]
        frames[1].fields["even"] = frames[1].fields["even"] * 2
        view = make_view(frames[0].grid, "mirrored", height=50)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_forge(Path(tmp) / "t.forge", frames, view)
            with zipfile.ZipFile(path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual((manifest["format"], manifest["version"]), ("forge-canvas", 1))
                self.assertEqual((manifest["width"], manifest["height"]), (view.width, view.height))
                ids = {layer["id"]: layer for layer in manifest["layers"]}
                for layer in manifest["layers"]:
                    png = archive.read(layer["file"])
                    self.assertEqual(int.from_bytes(png[16:20], "big"), view.width)
                    self.assertEqual(int.from_bytes(png[20:24], "big"), view.height)
                    if "parentId" in layer:
                        self.assertEqual(ids[layer["parentId"]]["kind"], "group")
                groups = [l for l in manifest["layers"] if l["kind"] == "group"]
                self.assertEqual([g["name"].split()[2] for g in groups], ["0.25", "0.25"])
                self.assertEqual([g["visible"] for g in groups], [True, False])  # newest on top
            bundle = read_forge(path)
            for original, loaded in zip(frames, bundle.frames):
                for key in original.fields:
                    np.testing.assert_array_equal(original.fields[key], loaded.fields[key])
                self.assertEqual(loaded.specs["odd"].parity, -1.0)
            norms = {(l["frame"], l["field"]): l["norm"] for l in bundle.layers}
            self.assertEqual(norms[(0, "even")], norms[(1, "even")])  # shared range across frames


@unittest.skipUnless((RUN / "final_checkpoint.npz").exists(), "cartoon_boundary_v2 run not present")
class CartoonCheckpointTests(unittest.TestCase):
    def test_layout_puts_punctures_on_the_axis(self) -> None:
        frame = load_cartoon_checkpoint(RUN)
        self.assertEqual(frame.grid.shape, (60, 120))
        w = frame.fields["W"]
        row, column = np.unravel_index(w.argmin(), w.shape)
        self.assertEqual(column, 0)  # first rho cell
        self.assertAlmostEqual(abs(frame.grid.centres(1)[row]), 0.39, delta=frame.grid.spacing[1])
        self.assertLess(np.abs(w - w[::-1]).max() / w.max(), 1e-4)  # equal masses: z-mirror symmetric
        self.assertLess(np.abs(frame.fields["shift_z"] + frame.fields["shift_z"][::-1]).max(), 1e-4)

    def test_parities_follow_the_cartoon_half_turn(self) -> None:
        specs = load_cartoon_checkpoint(RUN).specs
        self.assertEqual(specs["shift_x"].parity, -1.0)
        self.assertEqual(specs["shift_z"].parity, 1.0)
        self.assertEqual(specs["gamma_tilde_xz"].parity, -1.0)
        self.assertEqual(specs["gamma_tilde_xy"].parity, 1.0)
        self.assertEqual(specs["W"].parity, 1.0)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- ForgePlotLib
from forgeplotlib import Run, Surface, horizons, lic, render_split  # noqa: E402
from forgeplotlib.axes import Axes, fmt, log_ticks, nice_ticks  # noqa: E402

TESTBED = Path(__file__).resolve().parent / "runs" / "fpl_testbed" / "m_n120_fp64"


class DrawTests(unittest.TestCase):
    def test_horizontal_line_coverage_is_exact(self) -> None:
        s = Surface(20, 20, background=(0, 0, 0, 0))
        s.polyline(np.array([[2.0, 10.0], [18.0, 10.0]]), (1, 1, 1, 1), width=2.0)
        alpha = s.p[..., 3]
        np.testing.assert_allclose(alpha[9, 5:15], 1.0)
        np.testing.assert_allclose(alpha[10, 5:15], 1.0)
        np.testing.assert_allclose(alpha[8, 5:15], 0.0)

    def test_polyline_joins_do_not_double_alpha(self) -> None:
        s = Surface(30, 30, background=(0, 0, 0, 0))
        s.polyline(np.array([[5.0, 15.0], [15.0, 15.0], [25.0, 15.0]]), (1, 0, 0, 0.5), width=3.0)
        self.assertLessEqual(s.p[..., 3].max(), 0.5 + 1e-12)

    def test_text_renders_and_rotates(self) -> None:
        s = Surface(120, 120, background=(1, 1, 1, 1))
        w, h = s.text(60, 60, "α γ̃ 10⁻³", 14, anchor="mm")
        self.assertGreater(w, 20)
        self.assertLess(s.p[..., 0].min(), 0.5)
        s2 = Surface(120, 120, background=(1, 1, 1, 1))
        s2.text(60, 60, "label", 14, anchor="mm", rotate=90)
        ink = np.argwhere(s2.p[..., 0] < 0.5)
        self.assertGreater(np.ptp(ink[:, 0]), np.ptp(ink[:, 1]))  # taller than wide

    def test_tick_helpers(self) -> None:
        self.assertEqual(nice_ticks(0, 1, 5), [0.0, 0.2, 0.4, 0.6000000000000001, 0.8, 1.0])
        self.assertEqual(log_ticks(1e-6, 1e-2), [1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
        self.assertEqual(fmt(2.5e-5), "2.5×10⁻⁵")
        self.assertEqual(fmt(-0.25, 0.25), "−0.25")

    def test_axes_round_trip_transform(self) -> None:
        ax = Axes(Surface(200, 100), (10, 10, 180, 80), (1e-3, 1e1), (-1, 1), xscale="log")
        px = ax.to_px(np.array([1e-3, 1e1]), np.array([-1, 1]))
        np.testing.assert_allclose(px, [[10, 90], [190, 10]])


class FlowTests(unittest.TestCase):
    def test_lic_smooths_along_the_flow(self) -> None:
        vx, vy = np.ones((64, 64)), np.zeros((64, 64))
        out = lic(vx, vy, length=12)
        self.assertLess(np.diff(out, axis=1).std(), 0.5 * np.diff(out, axis=0).std())

    def test_split_view_uses_each_run_on_its_side(self) -> None:
        a, b = synthetic_frame(), synthetic_frame()
        b.fields["odd"] = b.fields["odd"] * 3
        view = make_view(a.grid, "mirrored", width=40)
        r = render_split(a, b, "odd", view)
        ra, _ = sample(a.fields["odd"], a.grid, -1.0, view)
        rb, _ = sample(b.fields["odd"], b.grid, -1.0, view)
        np.testing.assert_allclose(r.values[:, :20], ra[:, :20])
        np.testing.assert_allclose(r.values[:, 20:], rb[:, 20:])
        self.assertEqual(r.norm.vmax, -r.norm.vmin)  # one symmetric range for both halves


@unittest.skipUnless((TESTBED / "trajectory.json").exists(), "ForgePlotLib test bed not generated")
class TestbedTests(unittest.TestCase):
    def test_exact_horizon_curves_match_the_finder(self) -> None:
        run = Run(TESTBED)
        record = run.records[-1]
        hs = horizons(record)
        self.assertTrue(any(h.name == "common_outer" for h in hs))
        for h in hs:
            raw = (record.get("common") or {}).get(h.name) or record["individual"][h.name]
            theta = np.linspace(0, np.pi, 2001)
            r = h.radius(theta)
            # The finder's own min/max come from its quadrature nodes; the dense curve must enclose them.
            self.assertLessEqual(r.min(), raw["coordinate_radius_minimum"] * (1 + 1e-9))
            self.assertGreaterEqual(r.max(), raw["coordinate_radius_maximum"] * (1 - 1e-9))
            self.assertLess(abs(r.min() / raw["coordinate_radius_minimum"] - 1), 0.02)

    def test_frames_and_series(self) -> None:
        run = Run(TESTBED)
        self.assertGreater(len(run.frame_paths), 10)
        self.assertAlmostEqual(run.frame_times[-1], 0.5, places=6)
        t, h = run.series("H")
        self.assertEqual(len(t), len(run.records))
        self.assertTrue(np.all(h > 0))


@unittest.skipUnless((TESTBED / "trajectory.json").exists(), "ForgePlotLib test bed not generated")
class SheetTests(unittest.TestCase):
    def test_unmatched_masks_are_flagged_not_fitted(self) -> None:
        from forgeplotlib import puncture_sheet
        base = TESTBED.parent
        runs = [Run(base / n) for n in ("n096_fp64", "n120_fp64", "n144_fp64")]
        if not all((r.path / "trajectory.json").exists() for r in runs):
            self.skipTest("ladder not generated")
        page = puncture_sheet(runs[1], ladder=runs, dpi=72, width_in=10)
        # The red warning ink must be present in the C4 panel region (lower right).
        region = page.surface.straight()[-260:, -190:, :3]
        red = (region[..., 0] > 0.7) & (region[..., 1] < 0.3) & (region[..., 2] < 0.3)
        self.assertGreater(int(red.sum()), 20)


class IsolineTests(unittest.TestCase):
    def test_lines_sit_on_the_level_and_flat_regions_stay_empty(self):
        from forgeplotlib import Axes, Style, Surface
        from forgeplotlib.flow import isolines
        grid = Grid2D((40, 80), (0.0, -1.0), (1 / 40, 2 / 80), ("x", "z"), 0.0)
        X, Z = np.meshgrid(grid.centres(0), grid.centres(1))
        r = np.hypot(X, Z)
        cone = np.where(r < 0.8, 0.8 - r, 0.0)  # flat (zero gradient) outside r = 0.8
        frame = FieldFrame(grid, {"c": cone}, {"c": FieldSpec("c", "c")}, time=0, step=0, title="cone")
        s = Surface(200, 200, background=None)
        ax = Axes(s, (0, 0, 200, 200), (-1, 1), (-1, 1), style=Style(scale=1.0))
        isolines(ax, frame, "c", [0.3], (1, 0, 0, 1), 1.0)
        alpha = s.p[..., 3]
        Xp, Yp = ax.view().coordinates()
        rp = np.hypot(Xp, Yp)
        self.assertGreater(alpha[np.abs(rp - 0.5) < 0.002].min(), 0.75)
        # Total ink = circumference x width (radius 50 px, width 1 px), within 3%.
        self.assertAlmostEqual(alpha.sum() / (2 * np.pi * 50 * 1.0), 1.0, delta=0.03)
        self.assertEqual(float(alpha[rp > 0.85].max()), 0.0)  # regression: d must be inf where grad = 0
        self.assertEqual(float(alpha[rp < 0.4].max()), 0.0)


CARTER = Path(__file__).resolve().parent / "runs" / "fpl_carter128"


@unittest.skipUnless((CARTER / "star128.json").exists(), "Carter ForgePlotLib run not generated")
class CarterTests(unittest.TestCase):
    def test_folded_layout_and_initial_label(self):
        from forgeplotlib import CarterRun
        run = CarterRun(CARTER, "sc")
        f0 = run.frame(0)
        eq = run.equilibrium
        n = run.n
        # At t = 0 the label is exactly amplitude x ring profile, in the same fold.
        ring = eq["ring"].reshape(n, n // 2)
        amp = float(eq["amp"])
        np.testing.assert_allclose(f0.fields["label"][ring > 0], amp * ring[ring > 0], rtol=1e-12, atol=1e-18)
        # The ring is z-symmetric; a transposed read would not be.
        q = f0.fields["label"]
        self.assertLess(np.abs(q - q[::-1]).max(), 1e-12 * np.abs(q).max())
        # Support is the TOV ball: every active cell centre lies inside the exact surface.
        g = run.grid
        X, Z = np.meshgrid(g.centres(0), g.centres(1))
        r = np.hypot(X, Z)
        sup = f0.fields["support"] > 0
        self.assertLess(r[sup].max(), run.surface)
        self.assertGreater(r[~sup].min(), run.surface - 2 * g.spacing[0])

    def test_sheet_renders_finite(self):
        from forgeplotlib import CarterRun, carter_sheet
        page = carter_sheet(CarterRun(CARTER, "sc"), compare=CarterRun(CARTER, "normal_equal"), dpi=60)
        self.assertTrue(np.isfinite(page.surface.p).all())


class FormationFitTests(unittest.TestCase):
    """The estimators recover a known fold: Q = Q* + B tau +/- (A tau^1/2 + C tau^3/2)."""

    def test_fold_parameters_are_recovered(self):
        from forgeplotlib.formation import fit_o2, free_exponent
        t_star, A, B, C = 0.16321, 0.37, 1.4, -0.8
        t = 0.1645 + 0.001 * np.arange(60)
        tau = t - t_star
        odd = A * tau ** 0.5 + C * tau ** 1.5
        nxt = fit_o2(t, odd ** 2, 2)
        # O^2 = A^2 tau + 2AC tau^2 + C^2 tau^3: the quadratic fit truncates the cubic.
        self.assertAlmostEqual(nxt.t_star, t_star, delta=1e-4)
        self.assertAlmostEqual(nxt.A, A, delta=5e-3)
        lead = fit_o2(t, odd ** 2, 1)
        self.assertGreater(abs(lead.t_star - t_star), abs(nxt.t_star - t_star))  # next order is the better estimator
        free = free_exponent(t, odd, nxt.t_star)
        self.assertAlmostEqual(free["p"], 0.5, delta=0.01)
        self.assertAlmostEqual(free["t_star"], t_star, delta=5e-5)
