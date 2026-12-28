"""Command line interface."""

from __future__ import annotations

import csv
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Annotated, Optional

import typer

warnings.filterwarnings("ignore", category=SyntaxWarning)

from . import robustness  # noqa: E402
from .engines import Engines  # noqa: E402
from .imaging import INPUT_SUFFIXES, OUTPUT_FORMATS  # noqa: E402
from .payload import format_id  # noqa: E402
from .pipeline import Settings, Watermarker  # noqa: E402
from .store import PROJECT_ROOT, Store  # noqa: E402
from .visible import VisibleSettings  # noqa: E402

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False,
                  help="EnduringMark: protect and verify images with visible text, TrustMark and PixelSeal.")

DEFAULTS, VISIBLE = Settings(), VisibleSettings()
Text = Annotated[str, typer.Option(help="Visible text")]
Opacity = Annotated[float, typer.Option(help="Visible text opacity, 0.01 to 1")]
Size = Annotated[float, typer.Option(help="Text size as a fraction of the image's short side")]
Angle = Annotated[float, typer.Option(help="Text angle in degrees")]
Spacing = Annotated[float, typer.Option(help="Space between repeats, 1 = normal")]
Color = Annotated[str, typer.Option(help="auto, contrast, black, white or a colour such as #ff8800")]
Visible = Annotated[bool, typer.Option("--visible/--no-visible", help="Turn the visible text on or off")]
TrustMark = Annotated[float, typer.Option(help="TrustMark strength, 0 = off")]
PixelSeal = Annotated[float, typer.Option(help="PixelSeal strength, 0 = off")]


def find_images(paths: list[Path], recursive: bool = False) -> list[tuple[Path, Path]]:
    """(file, path relative to the given folder) for every image."""
    found = []
    for path in paths:
        if path.is_file():
            found.append((path, Path(path.name)))
        elif path.is_dir():
            files = path.rglob("*") if recursive else path.glob("*")
            found += [(f, f.relative_to(path)) for f in sorted(files)
                      if f.is_file() and f.suffix.lower() in INPUT_SUFFIXES]
        else:
            raise typer.BadParameter(f"{path} does not exist")
    if not found:
        raise typer.BadParameter("No images found")
    return found


def output_name(stem: str, recipient: str, image_id: int, fmt: str) -> str:
    label = re.sub(r"[^\w-]+", "_", recipient).strip("_")[:40]
    return "_".join(filter(None, [stem, label, format_id(image_id)])) + OUTPUT_FORMATS[fmt]


def _settings(**kwargs) -> Settings:
    try:
        settings = Settings(**kwargs)
        settings.validate()
        return settings
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


@app.command()
def protect(
    paths: Annotated[list[Path], typer.Argument(help="Images or folders")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder")] = PROJECT_ROOT / "output",
    recipient: Annotated[Optional[list[str]], typer.Option("--recipient", "-r", help="Who gets this copy. Repeat for one copy each.")] = None,
    note: Annotated[str, typer.Option(help="Private note stored in the database")] = "",
    recursive: Annotated[bool, typer.Option(help="Include subfolders")] = False,
    text: Text = VISIBLE.text, opacity: Opacity = VISIBLE.opacity, size: Size = VISIBLE.size,
    angle: Angle = VISIBLE.angle, spacing: Spacing = VISIBLE.spacing, color: Color = VISIBLE.color,
    visible: Visible = True, trustmark: TrustMark = DEFAULTS.trustmark, pixelseal: PixelSeal = DEFAULTS.pixelseal,
    format: Annotated[str, typer.Option(help="keep, jpeg, png or webp")] = DEFAULTS.format,
    quality: Annotated[int, typer.Option(help="JPEG/WebP quality, 50 to 100")] = DEFAULTS.quality,
) -> None:
    """Watermark images. Originals are never changed."""
    settings = _settings(visible=VisibleSettings(visible, text, opacity, size, angle, spacing, color),
                         trustmark=trustmark, pixelseal=pixelseal, format=format, quality=quality)
    marker, failed = Watermarker(Store()), 0
    for file, relative in find_images(paths, recursive):
        for person in recipient or [""]:
            try:
                result = marker.protect(file.read_bytes(), settings, name=file.name, recipient=person, note=note)
                target = out / relative.parent / output_name(file.stem, person, result.image_id, result.format)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(result.data)
            except (ValueError, OSError) as error:
                failed += 1
                typer.secho(f"{file}: {error}", fg="red", err=True)
                continue
            typer.echo(f"{format_id(result.image_id)}  {target}")
            for warning in result.warnings:
                typer.secho(f"  Warning: {warning}", fg="yellow", err=True)
    if failed:
        raise typer.Exit(1)


@app.command()
def verify(
    paths: Annotated[list[Path], typer.Argument(help="Images or folders to check")],
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Check images for your watermarks. Exit code 1 if any image has none."""
    marker, reports, all_found = Watermarker(Store()), [], True
    for file, _ in find_images(paths):
        try:
            report = marker.verify(file.read_bytes())
        except ValueError as error:
            typer.secho(f"{file}: {error}", fg="red", err=True)
            all_found = False
            continue
        all_found &= report.found
        if as_json:
            reports.append({"file": str(file)} | report.to_dict())
            continue
        typer.secho(str(file), bold=True)
        if not report.found:
            typer.secho("  No watermark found", fg="yellow")
            continue
        typer.secho(f"  ID {format_id(report.image_id)}", fg="green")
        if report.record:
            r = report.record
            typer.echo(f"  Source {r.source_name}, recipient {r.recipient or '-'}, created {r.created_at}")
        else:
            typer.echo("  Signed with your key, but not in this database")
        for label, layer in (("TrustMark", report.trustmark), ("PixelSeal", report.pixelseal)):
            detail = f"yes{' (using the reference)' if layer.aligned else ''}" if layer.found else "no"
            if layer.found and layer.bit_accuracy is not None:
                detail += f", {layer.bit_accuracy:.0%} of bits, chance of coincidence below {layer.false_positive:.0e}"
            typer.echo(f"  {label}: {detail}")
        if report.comparison.found:
            typer.echo("  Copy comparison: matches this copy, chance of coincidence about "
                       f"{report.comparison.false_positive:.0e}")
        v = report.visible
        typer.echo(f"  Visible text: {'confirmed' if v.confirmed else 'not confirmed'}"
                   + (f", about {v.text_px:.0f} px tall" if v.text_px else ""))
        if report.conflict:
            typer.secho("  The two invisible marks disagree. The image may combine several copies.", fg="yellow")
    if as_json:
        typer.echo(json.dumps(reports, indent=2, ensure_ascii=False))
    if not all_found:
        raise typer.Exit(1)


@app.command("test")
def test_robustness(
    paths: Annotated[list[Path], typer.Argument(help="Original images or folders")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Report folder")] = PROJECT_ROOT / "reports",
    text: Text = VISIBLE.text, opacity: Opacity = VISIBLE.opacity, size: Size = VISIBLE.size,
    angle: Angle = VISIBLE.angle, spacing: Spacing = VISIBLE.spacing, color: Color = VISIBLE.color,
    visible: Visible = True, trustmark: TrustMark = DEFAULTS.trustmark, pixelseal: PixelSeal = DEFAULTS.pixelseal,
) -> None:
    """Crop, resize, resample and convert marked copies, then report which marks survive."""
    settings = _settings(visible=VisibleSettings(visible, text, opacity, size, angle, spacing, color),
                         trustmark=trustmark, pixelseal=pixelseal)
    files = find_images(paths)
    images = [(str(relative), file.read_bytes()) for file, relative in files]
    outcomes = []
    with typer.progressbar(robustness.run(images, settings, Engines()),
                           length=len(images) * len(robustness.ATTACKS), label="Testing", file=sys.stderr) as bar:
        outcomes.extend(bar)
    rows = robustness.summarize(outcomes)
    out.mkdir(parents=True, exist_ok=True)
    table = robustness.to_markdown(rows)
    (out / "robustness.md").write_text(f"# Robustness ({len(images)} images)\n\n{table}\n", encoding="utf-8")
    with open(out / "robustness.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "attack", "correct", "wrong_id", "trustmark", "trustmark_aligned", "pixelseal",
                         "pixelseal_aligned", "pixelseal_bit_accuracy", "comparison", "visible", "visible_score", "text_px"])
        for o in outcomes:
            t, p, v = o.report.trustmark, o.report.pixelseal, o.report.visible
            writer.writerow([o.image, o.attack, o.correct, o.wrong_id, t.found, t.aligned, p.found, p.aligned,
                             p.bit_accuracy, o.report.comparison.found, v.confirmed, v.score, v.text_px])
    typer.echo(table)
    typer.echo(f"\nSaved to {out}")


@app.command("list")
def list_records(limit: Annotated[int, typer.Option(help="Number of entries")] = 50) -> None:
    """Show issued watermarks, newest first."""
    for r in Store().list(limit):
        typer.echo(f"{format_id(r.image_id)}  {r.created_at}  {r.source_name}  {r.recipient or '-'}  {r.note}")


@app.command()
def web(port: Annotated[int, typer.Option(help="Port on this computer")] = 8765) -> None:
    """Open the local web page. It is only reachable from this computer."""
    import threading
    import webbrowser

    import uvicorn

    from .web import create_app

    url = f"http://127.0.0.1:{port}"
    typer.echo(f"Running at {url} (Ctrl+C to stop)")
    threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    app()
