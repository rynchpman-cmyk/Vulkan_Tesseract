"""ForgePlotLib: solver-native plotting for Vulkan Tesseract.

Layers, bottom up:
  frame    FieldFrame / FieldSpec / Grid2D: named 2D fields + parity
  sources  solver output -> FieldFrame (Modified Cartoon checkpoints and frames)
  runs     the run-output contract (configuration, trajectory, frames)
  render   sampling (with axis parity), norms, colormaps -> float RGBA
  draw     own rasterizer: antialiased curves, discs, hatching, FreeType text
  axes     axes, ticks, colour bars, scale bars, legends
  geometry exact MOTS curves, punctures, constraint masks, cell grid
  flow     LIC, split-meridional views, strain glyphs, isolines
  carter   two-current Carter stars: loader, exact star geometry, kymograph, sheet
  sheet    experiment-sheet templates
  forge    .forge archives for Forge Canvas (+ embedded raw fields)
"""

from .axes import Axes, Style, colorbar, describe_norm
from .draw import Surface
from .flow import isolines, lic, render_lic, render_split, strain_glyphs
from .forge import ForgeBundle, LayerPlan, read_forge, write_forge
from .frame import FieldFrame, FieldSpec, Grid2D
from .geometry import Horizon, constraint_masks, draw_cells, draw_horizons, draw_masks, draw_punctures, horizons
from .png import encode_png, quantize, write_png
from .render import Norm, Raster, View, auto_norm, make_view, render_field, sample
from .runs import Run
from .sheet import Page, puncture_sheet
from .sources import DEFAULT_CARTOON_FIELDS, load_cartoon_checkpoint
from .carter import CarterRun, carter_sheet, draw_star, equator_kymograph

__all__ = [name for name in dir() if not name.startswith("_")]
