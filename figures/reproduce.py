"""Offline plotting from recorded metrics. Run python reproduce.py --help."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def choose_font(request):
    from matplotlib.font_manager import FontProperties, findfont
    if request != "stix":
        try:
            for style, weight in (("normal", "normal"), ("normal", "bold"), ("italic", "normal")):
                prop = FontProperties(family=["Times New Roman"], style=style, weight=weight)
                findfont(prop, fallback_to_default=False)
            return "Times New Roman"
        except ValueError:
            if request == "times":
                raise SystemExit("Times New Roman unavailable. Use --font auto or --font stix.")
    return "STIXGeneral"


def render(out, request):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from charts import draw_gaps, draw_settings
    from diagram import draw_diagram, read_example
    from results import rebuild

    mpl.rcdefaults()
    font = choose_font(request)
    mpl.rcParams.update({
        "font.family": font, "font.size": 8.4, "axes.labelsize": 8.5,
        "axes.titlesize": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.55, "axes.unicode_minus": True, "hatch.linewidth": 0.45,
        "text.usetex": False,
    })
    print(f"Font: {font}")
    data = HERE / "data"
    example = read_example(data / "illustration.csv")
    values = rebuild(data, out)
    for name, draw, inputs in (("Fig1", draw_diagram, example),
                               ("gaps", draw_gaps, values),
                               ("settings", draw_settings, values)):
        fig = draw(inputs)
        try:
            fig.savefig(out / f"{name}.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
            fig.savefig(out / f"{name}.png", dpi=360)
        finally:
            plt.close(fig)
        print(f"Wrote {name}.pdf and {name}.png")


def main():
    parser = argparse.ArgumentParser(description="Recompute and draw all three VCCG-MAFC figures.")
    parser.add_argument("--out", type=Path, default=Path("out"), help="Directory for PDFs, PNGs and CSVs")
    parser.add_argument("--font", choices=("auto", "times", "stix"), default="auto",
                        help="Prefer Times New Roman if installed, or use bundled STIXGeneral")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Keep even transient Matplotlib configuration, cache and temp files inside --out.
    with tempfile.TemporaryDirectory(dir=out, prefix=".mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["XDG_CACHE_HOME"] = cache
        tempfile.tempdir = cache
        render(out, args.font)


if __name__ == "__main__":
    main()

