# Watermark

Protects images with three layers and checks whether they survive editing.

| Layer | Purpose |
|---|---|
| Visible text | Tiled text that scales with the image and switches between black and white (or the most different colour) per area |
| [TrustMark](https://github.com/adobe/trustmark) | Invisible ID, readable with your key even without the database |
| [PixelSeal](https://github.com/facebookresearch/videoseal) | Invisible signed code, very resistant to cropping |

Every copy gets its own ID. The ID, recipient, settings and a small reference picture are stored in a local database.
Images never leave your computer.

## Setup

Requires [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is used if available, otherwise the CPU.

```
uv sync
```

The first use downloads the models (about 1.3 GB, reduced to about 0.4 GB on disk).

## Use

```
uv run watermark web                                  # local web page with live preview
uv run watermark protect photo.jpg                    # saves to output/
uv run watermark protect photos/ -r Anna -r Ben       # one traceable copy per person
uv run watermark protect photo.jpg --text "© Me" --opacity 0.12 --size 0.06 --color contrast
uv run watermark verify suspect.webp                  # exit code 1 if nothing is found
uv run watermark test photos/                         # writes reports/robustness.md and .csv
uv run watermark list                                 # issued IDs
```

Add `--help` to any command for all options. A strength of 0 turns an invisible layer off.

## Back up `data/`

- `data/secret.key`: without it, your invisible marks cannot be verified. Anyone who has it can forge them.
- `data/watermarks.db`: needed for PixelSeal, recipients, and the checks that use the reference picture.

Set `WATERMARK_HOME` to keep this folder elsewhere.

## How checking works

1. Both invisible marks are read directly.
2. If one is missing, the image is lined up with the stored references, which undoes crops and rotation, and read again.
3. If both are still unreadable, the tool simulates every copy issued of that picture and tests which one fits.
4. The visible text is confirmed by comparing the image with the reference, not by reading the letters.

## Limits

- A missing watermark does not prove an image is not yours. Small crops, heavy edits and AI regeneration can destroy the marks.
- Someone could copy a mark from one of your images onto another, so always compare the picture with the reference.
- PixelSeal is a public model. Others can damage or overwrite its mark, but cannot create a valid ID without your key.
- The reference search covers the 300 most recent source pictures.
- Metadata such as EXIF and GPS is not copied to the output. Colour profiles are kept.

## Development

```
uv run pytest                      # everything
uv run pytest -m "not models"      # fast tests, no model download
```
