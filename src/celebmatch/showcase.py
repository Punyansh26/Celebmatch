"""Export the educational showcase for static hosting without Python or ML at runtime."""

import argparse
import re
from pathlib import Path
from shutil import copyfile

PACKAGE = Path(__file__).resolve().parent
WEB = PACKAGE / "web"
BASELINE = PACKAGE.parents[1] / "docs" / "assets" / "baseline.svg"


def export_showcase(output: Path) -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    local_blocks = r"^[ \t]*<!-- local-lab:start -->\n.*?^[ \t]*<!-- local-lab:end -->\n"
    page, removed = re.subn(local_blocks, "", page, flags=re.MULTILINE | re.DOTALL)
    if not removed or "<!-- local-lab:" in page:
        raise ValueError("Local photo lab links must be enclosed in local-lab markers.")

    assets = {
        **{f"static/{name}": WEB / name for name in ("style.css", "lessons.css", "lessons.js", "favicon.png")},
        **{f"demo/{name}": PACKAGE / "demo" / name for name in ("collins.jpg", "hopper.jpg")},
        "figures/baseline.svg": BASELINE,
    }
    for name, path in assets.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, destination)
    (output / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("dist"))
    args = parser.parse_args()
    export_showcase(args.output)
    print(f"Showcase exported to {args.output.resolve()}.")


if __name__ == "__main__":
    main()
