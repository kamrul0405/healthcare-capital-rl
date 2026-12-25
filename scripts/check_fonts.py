"""Audit embedded publication fonts (optional PyMuPDF dependency)."""
import argparse
from pathlib import Path
import re


def family(name):
    return re.sub(r"^[A-Z]{6}\+", "", name)


def inspect_pdf(path, allow_math=False):
    import fitz

    font_names = set()
    with fitz.open(path) as doc:
        if not len(doc):
            raise ValueError(f"No pages: {path}")
        for page in doc:
            for xref, _, _, name, *_ in page.get_fonts():
                name = family(name)
                font_names.add(name)
                if not doc.extract_font(xref)[3]:
                    raise ValueError(f"Unembedded font {name} in {path}")
    if not any(name.startswith("TimesNewRoman") for name in font_names):
        raise ValueError(f"No Times New Roman font in {path}")
    extra = {
        name for name in font_names
        if not name.startswith("TimesNewRoman")
        and not (allow_math and name.startswith(("NewTXMI", "txsy", "txex", "txmia")))
    }
    if extra:
        raise ValueError(f"Unexpected fonts in {path}: {', '.join(sorted(extra))}")
    return sorted(font_names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Also inspect the manuscript; NewTX math symbols are allowed")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "figures").rglob("*.pdf"))
    if not files:
        raise FileNotFoundError("No figure PDFs found")
    for path in files:
        print(path.relative_to(root), ":", ", ".join(inspect_pdf(path)))
    if args.paper:
        print(args.paper, ":", ", ".join(inspect_pdf(args.paper, allow_math=True)))
    print(f"Times New Roman embedded in all {len(files)} figure PDFs.")


if __name__ == "__main__":
    main()

