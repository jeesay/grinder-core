from pathlib import Path
from typing import Annotated

import mrcfile
import numpy as np
from skimage import io
import typer

app = typer.Typer(
    help="Convert an EER .gain TIFF reference into a reciprocal .mrc gain file."
)


def convert_tif_to_mrc(tiff_path: Path, output_mrc_path: Path,reciprocal: bool = False, flipv: bool = False,fliph: bool = False,rot: int = 0) -> None:
    # Load
    img = io.imread(tiff_path).astype(np.float32)
    output = img.copy()
    # Transform
    if reciprocal:
        output = np.zeros_like(img, dtype=np.float32)
        nonzero = img != 0
        output[nonzero] = 1.0 / img[nonzero]

    if flipv:
        output = output[::-1,:]

    if fliph:
        output = output[:,::-1]

    if rot != 0:
        # TODO
        pass
    # Save
    output_mrc_path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(output_mrc_path, overwrite=True) as mrc:
        mrc.set_data(output)


@app.command()
def main(
    input_file: Annotated[
        Path,
        typer.Option(
            "-i",
            "--input",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to the input TIFF file.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output",
            dir_okay=False,
            writable=True,
            help="Path for the output MRC file.",
        ),
    ],
    rcprcl: Annotated[
        bool,
        typer.Option(
            "-r",
            "--reciprocal",
            dir_okay=False,
            writable=True,
            help="reciprocal gainref calculated if True"
        ),
    ] = False,
    flipv: Annotated[
        bool,
        typer.Option(
            "-v",
            "--flipv",
            dir_okay=False,
            writable=True,
            help="Flip vertically"
        ),
    ] = False,
    fliph: Annotated[
        bool,
        typer.Option(
            "-h",
            "--fliph",
            dir_okay=False,
            writable=True,
            help="Flip horizontally"
        ),
    ] = False,
    rot: Annotated[
        int,
        typer.Option(
            "-a",
            "--rot",
            dir_okay=False,
            writable=True,
            help="Apply a rotation of 90, 180, 270 degrees"
        ),
    ] = 0,
) -> None:
    """Convert a TIFF .gain file to a reciprocal .mrc file."""
    convert_tif_to_mrc(input_file, output_file,rcprcl,flipv,fliph,rot)
    typer.echo(f"Wrote reciprocal gain to {output_file}")


if __name__ == "__main__":
    app()
