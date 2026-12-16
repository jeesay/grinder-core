from pathlib import Path
from typing import Annotated

import mrcfile
import numpy as np
from skimage import io
import typer

app = typer.Typer(
    help="Convert an EER .gain TIFF reference into a reciprocal .mrc gain file."
)


def convert_eer_gain_to_mrc(gain_tiff_path: Path, output_mrc_path: Path,reciprocal: bool = False) -> None:
  gain = io.imread(gain_tiff_path).astype(np.float32)

  if reciprocal:
    reciprocal_gain = np.zeros_like(gain, dtype=np.float32)
    nonzero = gain != 0
    reciprocal_gain[nonzero] = 1.0 / gain[nonzero]
  else:
   reciprocal_gain = gain
    
  output_mrc_path.parent.mkdir(parents=True, exist_ok=True)
  with mrcfile.new(output_mrc_path, overwrite=True) as mrc:
    mrc.set_data(reciprocal_gain)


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
            help="Path to the input .gain TIFF file.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output",
            dir_okay=False,
            writable=True,
            help="Path for the output reciprocal .mrc file.",
        ),
    ],
    reciprocal: Annotated[
        bool,
        typer.Option(
            "-r",
            "--reciprocal",
            dir_okay=False,
           writable=True,
            help="reciprocal gainref calculated if True"
        ),
    ] = False,
) -> None:
  """Convert a TIFF .gain file to a reciprocal .mrc file."""
  convert_eer_gain_to_mrc(input_file, output_file)
  typer.echo(f"Wrote reciprocal gain to {output_file}")


if __name__ == "__main__":
  app()
