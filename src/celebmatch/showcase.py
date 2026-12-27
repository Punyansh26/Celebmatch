"""Export the portfolio and lessons for offline viewing or static hosting."""

import argparse
import json
import re
from pathlib import Path
from shutil import copyfile

PACKAGE = Path(__file__).resolve().parent
WEB = PACKAGE / "web"
BASELINE = PACKAGE.parents[1] / "docs" / "assets" / "baseline.svg"
PORTFOLIO = WEB / "portfolio.html"
EVIDENCE = WEB / "portfolio"


def static_page(template: Path) -> str:
    page = template.read_text(encoding="utf-8")
    local_blocks = r"^[ \t]*<!-- local-lab:start -->\n.*?^[ \t]*<!-- local-lab:end -->\n"
    page, removed = re.subn(local_blocks, "", page, flags=re.MULTILINE | re.DOTALL)
    if not removed or "<!-- local-lab:" in page:
        raise ValueError("Local photo lab links must be enclosed in local-lab markers.")
    return page


def export_showcase(output: Path) -> None:
    page = static_page(PORTFOLIO)
    payload = {
        "trace": json.loads((EVIDENCE / "trace.json").read_text()),
        "synthetic": json.loads((WEB / "verification.json").read_text()),
    }
    if (EVIDENCE / "lfw.json").is_file():
        payload["lfw"] = json.loads((EVIDENCE / "lfw.json").read_text())
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    page = page.replace("</body>", f'<script type="application/json" id="portfolio-data">{encoded}</script>\n</body>')

    portraits = {f"demo/{name}": PACKAGE / "demo" / name for name in ("collins.jpg", "hopper.jpg")}
    assets = {
        **{f"static/{name}": WEB / name for name in ("portfolio.css", "portfolio.js", "face-tester.js", "favicon.png")},
        **{f"static/portfolio/{path.name}": path for path in EVIDENCE.iterdir() if path.suffix in {".png", ".webp"}},
        **portraits,
        **{f"lessons/{url}": source for url, source in portraits.items()},
        **{f"lessons/static/{name}": WEB / name for name in ("style.css", "lessons.css", "lessons.js", "favicon.png")},
        "lessons/figures/baseline.svg": BASELINE,
    }
    for name, path in assets.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, destination)
    (output / "index.html").write_text(page, encoding="utf-8")
    (output / "lessons" / "index.html").write_text(static_page(WEB / "index.html"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("dist"))
    args = parser.parse_args()
    export_showcase(args.output)
    print(f"Showcase exported to {args.output.resolve()}.")


if __name__ == "__main__":
    main()
