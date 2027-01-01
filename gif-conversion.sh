#!/bin/bash

# 1 ARG (no flag) - OUTPUT FILENAME (without .gif)

if [ -z "$1" ]; then
  echo "Usage: $0 <output_name_without_gif>" >&2
  exit 1
fi

out="${1%.gif}"

ffmpeg -i balls.mp4 -filter_complex "fps=30,scale=360:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" -loop 0 "${out}.gif"