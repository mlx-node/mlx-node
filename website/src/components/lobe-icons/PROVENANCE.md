# Model maker marks

`marks.ts` holds the path data of seven icons of the npm package `@lobehub/icons-static-svg` 1.106.0
(https://github.com/lobehub/lobe-icons), license MIT. Each string is the `d` attribute of a `<path>` in
`icons/<key>.svg`, byte for byte, in file order. The files' `width`, `height`, `style` and `<title>` are not copied:
`src/ui/MakerMark.tsx` draws the paths on the files' own `viewBox="0 0 24 24"` with `fill="currentColor"` and
`fill-rule="evenodd"`, so a mark takes the text color in both themes.

| Key        | File                 | Bytes | Paths | sha256 of the file (first 16) |
| ---------- | -------------------- | ----- | ----- | ----------------------------- |
| `qwen`     | `icons/qwen.svg`     | 1041  | 1     | `b2c16efc3bd32b88`            |
| `google`   | `icons/google.svg`   | 900   | 4     | `c4bb45d362cb0a98`            |
| `meta`     | `icons/meta.svg`     | 1735  | 1     | `805ef9a35305393e`            |
| `liquid`   | `icons/liquid.svg`   | 524   | 1     | `4727b1cbd33bd256`            |
| `nvidia`   | `icons/nvidia.svg`   | 1030  | 1     | `5a419b99e0ffdbfb`            |
| `deepseek` | `icons/deepseek.svg` | 2189  | 1     | `8f9443e351b6dacc`            |
| `tencent`  | `icons/tencent.svg`  | 282   | 1     | `24f53f9f8195a04d`            |

The npm package ships no LICENSE file. `LICENSE` in this folder is
https://github.com/lobehub/lobe-icons/blob/c8ae5438f87f05ebf72cd686c83c06efa244e253/LICENSE, byte for byte (1064
bytes, sha256 `add9d7531d1b21646317a8958e38fc727506fa39d24bdecb44154d943c82753a`).

## Which mark a maker gets

A mark is the mark of the maker name shown next to it, nothing else: Tencent gets `tencent` (not the Hunyuan mark),
Google gets `google` (not the Gemma mark), Meta gets `meta`. A maker with no mark in this set gets a letter tile (its
initials as text, `letters` in `src/data/models.ts`), never a drawn logo.

## Trademarks

The MIT license covers LobeHub's drawings, not the marks. The marks are trademarks of their owners (Alibaba, Google,
Meta, Liquid AI, NVIDIA, DeepSeek and Tencent). The site shows each one only to name the maker of a model that
mlx-node runs (nominative use), in one color, the text color. A line under the orbit says that showing a mark does not
mean its maker endorses mlx-node. The makers' brand guidelines were not checked. If a maker objects, give it a letter
tile: in `src/data/models.ts` change its `mark` to `letters`.
