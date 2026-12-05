from pathlib import Path
import os
from matplotlib import font_manager
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("CS230_FIGURE_OUTPUT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
