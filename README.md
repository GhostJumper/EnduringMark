# EnduringMark

**Create a different watermarked copy of a photo for each recipient, then check which copy you have.**
EnduringMark combines visible text with two invisible marks. It works locally from a browser or the command line.
Your images stay on your computer, and the originals are never modified.

## Quick start

To run without installing Python or Git, see [Docker](#docker).

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Clone the repository and run these commands from its root:

```sh
uv sync --locked
uv run enduringmark web
```

The browser opens at <http://127.0.0.1:8765>. In **Protect**, choose a photo, change the visible text to
your own credit and enter `Anna; Ben` to make two copies. Open **Verify** and select one of the saved
files to see its ID, recipient and original reference image. Press `Ctrl+C` in the terminal to stop the app.

- The default installation targets **Python 3.12 on x86-64 Windows and Linux**. uv can install Python for you.
- PyTorch uses an NVIDIA GPU when available; otherwise it runs on the CPU. The CUDA-enabled dependencies
  take several GB. For CPU only, including on Linux ARM64, use `uv sync --locked --no-group cuda --group cpu`
  and `uv run --no-sync enduringmark web` instead.
- The first operation that uses the models downloads about 1.3 GB in addition to the dependencies.
  About 0.4 GB of model weights remain on disk.

## Docker

Save [compose.yaml](compose.yaml) in a folder and run the following command there with Docker running
Linux containers. This uses the [Docker Hub image](https://hub.docker.com/r/unrea1/enduringmark) for
**AMD64 or ARM64 CPUs**.

```sh
docker compose up -d
```

For **NVIDIA GPUs on AMD64**, also save [compose.cuda.yaml](compose.cuda.yaml) in the same folder.
Use Docker Compose 2.30 or newer and a Docker host with NVIDIA GPU support, then run this instead:

```sh
docker compose -f compose.yaml -f compose.cuda.yaml up -d
```

Open <http://127.0.0.1:8765> manually. The app has no login, so keep the port bound to localhost.
Add `--pull always` to the same command to update. To pin a release, set `ENDURINGMARK_TAG=0.1.1`
or `ENDURINGMARK_TAG=0.1.1-cuda` in a `.env` file next to the Compose files.

Both variants use the same project-scoped `enduringmark-data` volume at `/data`. It holds the key,
database, generated copies (`/data/output`) and models (`/data/models`, about 1.3 GB downloaded on
first use). This volume is separate from a native installation. Back up `/data/secret.key` and
`/data/watermarks.db` together.
`docker compose down` keeps the volume; **`docker compose down -v` deletes it**.

To build locally from a checkout, choose one of these commands and set `ENDURINGMARK_TAG` to `local`
or `local-cuda` before running the corresponding Compose command above:

```sh
docker build -t unrea1/enduringmark:local .
docker build --build-arg ACCELERATOR=cuda -t unrea1/enduringmark:local-cuda .
```

## Command line

Put some originals in a `photos/` folder or pass a path to an individual image.

```sh
# Make one copy per recipient in output/
uv run enduringmark protect photos -r Anna -r Ben --text "© Your Name"

# Check a copy, even if it was renamed or converted
uv run enduringmark verify suspect.webp

# Show recently issued IDs and recipients
uv run enduringmark list

# Measure which marks survive 30 edits plus an unchanged baseline
uv run enduringmark test photos
```

Use `--no-visible` to omit the text, or customise it with `--opacity 0.12 --size 0.06 --color contrast`.
Set `--trustmark 0` or `--pixelseal 0` to disable an invisible layer when embedding.
`verify` accepts `--json` and exits with code 1 if any image has no recognised mark.
`test` uses a temporary database and writes `reports/robustness.md` and `reports/robustness.csv`.
Add `--help` to any command for more options.

EnduringMark reads still images including JPEG, PNG, WebP, TIFF, HEIC and AVIF. It writes JPEG, PNG
or WebP, using PNG when the input format cannot be kept. EXIF and GPS metadata are not copied.

## How verification works

| Layer | What it tells you |
|---|---|
| Visible text | A tiled pattern adapts to local colours. Verification compares the pattern with a stored reference rather than reading the letters. |
| [TrustMark](https://github.com/adobe/trustmark) | An invisible copy ID with a short keyed tag can be read with your key even without the database. |
| [PixelSeal](https://github.com/facebookresearch/videoseal) | A second invisible code is matched against the IDs in your local database. |

If a mark is missing, EnduringMark tries to align the image with a stored reference to compensate for
cropping or rotation. When neither mark is readable, it can compare the image with simulations of the
copies issued for that original. The reference search covers the 300 most recent source images.

**A match is a clue, not proof of ownership or of who shared a file.** Compare the checked image with
the reference: marks can be copied to a different picture. Heavy edits, small crops or AI regeneration
can also destroy a mark. Use **Robustness test** to check how your own images and settings hold up.

## Private data and backups

Back up these two files together and keep them private:

| File | Why it matters |
|---|---|
| `data/secret.key` | Verifies your invisible marks. Anyone with this key can generate marks in your name. |
| `data/watermarks.db` | Stores IDs, recipients, notes, settings and small reference images. Required for PixelSeal matching and reference checks. |

Recipient names appear in output filenames, for example `photo_Anna_1234ABCD.jpg`. Rename the file
before sharing if the label is private. Renaming does not change the embedded marks.

To remove a copy from the database, open **History**, choose **Delete** on its row and confirm.
This permanently removes that entry and its reference image, not your image files or secret key.
PixelSeal can no longer match that copy, but TrustMark may still read its ID.

Set `ENDURINGMARK_HOME` to keep the data directory elsewhere or `ENDURINGMARK_DEVICE=cpu` to force CPU use.
`ENDURINGMARK_ROOT` changes the parent of `output/`, `reports/` and the default `data/` directory.
If upgrading, keep your existing data directory. The `watermark` command and the `WATERMARK_HOME` and
`WATERMARK_DEVICE` settings still work; the new settings take precedence.

## Development

```sh
uv run --locked pytest -m "not models"  # fast checks, no model downloads
uv run --locked pytest                  # includes real-model tests on generated images
```

GitHub Actions runs the fast checks on pushes and pull requests. When reporting an issue, use a synthetic
image and remove private filenames, recipients and notes from any output you share.

### Publishing Docker releases

Create `unrea1/enduringmark` on Docker Hub. In the GitHub repository, open
**Settings > Secrets and variables > Actions** and add:

- Variable `DOCKERHUB_USERNAME`: `unrea1`
- Secret `DOCKERHUB_TOKEN`: a Docker Hub access token with read/write permission

Allow GitHub Actions to create tags and releases.

The [Docker workflow](.github/workflows/docker.yml) builds pull requests without publishing. Every
successful push to `main`, including a merged pull request, releases the next patch after the highest
stable `vX.Y.Z` Git tag or the project version, starting at `v0.1.1`. It tags the triggering commit and
creates a GitHub release without committing a version bump. Re-running an already released commit
does not create another version.

| Image | Rolling tags | Example pinned tags |
|---|---|---|
| CPU | `latest`, `0.1`, `0` | `0.1.1`, `sha-<commit>` |
| NVIDIA CUDA 12.6 | `cuda`, `0.1-cuda`, `0-cuda` | `0.1.1-cuda`, `sha-<commit>-cuda` |

## License

EnduringMark is licensed under the [GNU Affero General Public License v3.0 only](LICENSE).
The [TrustMark](https://github.com/adobe/trustmark#license) and
[PixelSeal](https://github.com/facebookresearch/videoseal#license) models are downloaded separately
and retain their upstream licenses.
