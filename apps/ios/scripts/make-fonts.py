"""Makes the app's font files from the desktop app's npm packages (latin and latin-ext, one file for each weight).

uv run --with fonttools --with brotli python apps/ios/scripts/make-fonts.py node_modules/@fontsource-variable apps/ios/Portato/Fonts
"""

import os
import sys
import tempfile

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.merge import Merger

root, out = sys.argv[1], sys.argv[2]
work = tempfile.mkdtemp()
jobs = [
    (
        "inter",
        "Inter",
        [
            ("Regular", 400, False),
            ("Medium", 500, False),
            ("Bold", 700, False),
            ("Italic", 400, True),
            ("BoldItalic", 700, True),
        ],
    ),
    ("geist", "Geist", [("Regular", 400, False), ("Medium", 500, False)]),
    ("geist-mono", "Geist Mono", [("Regular", 400, False), ("Medium", 500, False)]),
]
for pkg, family, faces in jobs:
    for style, weight, italic in faces:
        parts = []
        for subset in ("latin", "latin-ext"):
            src = f"{root}/{pkg}/files/{pkg}-{subset}-wght-{'italic' if italic else 'normal'}.woff2"
            font = TTFont(src)
            font.flavor = None
            limits = {a.axisTag: (weight if a.axisTag == "wght" else a.defaultValue) for a in font["fvar"].axes}
            font = instancer.instantiateVariableFont(font, limits, inplace=False)
            path = f"{work}/{pkg}-{style}-{subset}.ttf"
            font.save(path)
            parts.append(path)
        merged = Merger().merge(parts)
        ps = family.replace(" ", "") + "-" + style
        linked = style in ("Regular", "Bold", "Italic", "BoldItalic")
        words = {"BoldItalic": "Bold Italic"}.get(style, style)
        license = [r for r in TTFont(parts[0])["name"].names if r.nameID in (0, 13, 14)]
        name = merged["name"]
        name.names = []
        for r in license:
            name.setName(r.toUnicode(), r.nameID, 3, 1, 0x409)
        put = lambda i, t: name.setName(t, i, 3, 1, 0x409)
        put(1, family if linked else f"{family} {style}")
        put(2, words if linked else "Regular")
        put(3, f"{ps};Portato")
        put(4, f"{family} {words}")
        put(5, "Version 1.0")
        put(6, ps)
        put(16, family)
        put(17, words)
        os2 = merged["OS/2"]
        os2.usWeightClass = weight
        os2.fsSelection = (
            (os2.fsSelection & ~0x61)
            | (0x01 if italic else 0)
            | (0x20 if weight == 700 else 0)
            | (0x40 if style == "Regular" else 0)
        )
        merged["head"].macStyle = (1 if weight == 700 else 0) | (2 if italic else 0)
        merged.save(f"{out}/{ps}.ttf")
        print(
            ps,
            len(merged.getGlyphOrder()),
            len(merged.getBestCmap()),
            os.path.getsize(f"{out}/{ps}.ttf"),
            "tnum" in {f.FeatureTag for f in merged["GSUB"].table.FeatureList.FeatureRecord}
            if "GSUB" in merged
            else None,
            [n.nameID for n in license],
        )
