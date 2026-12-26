#!/bin/sh
# The four moving pictures in README.md: smaller copies of four films in figures/. GitHub plays no films from a
# repository, but it shows moving WebP pictures.
# Needs ffmpeg and img2webp (part of libwebp). Writes to out/previews/, 20 seconds.
# Run: sh code/render/previews.sh      (from any folder)
set -eu
cd "$(dirname "$0")/../.."
mkdir -p out/previews

preview() { # name, width in pixels, pictures per second, quality, most pictures between two complete ones
  pictures=$(mktemp -d)
  ffmpeg -v error -i "figures/$1.mp4" -an -vf "fps=$3,scale=$2:-2:flags=lanczos" "$pictures/%04d.png"
  img2webp -loop 0 -kmin 3 -kmax "$5" -lossy -q "$4" -m 4 -d $((1000 / $3)) "$pictures"/*.png \
    -o "out/previews/$1.webp" >/dev/null 2>&1
  rm -r "$pictures"
  ls -l "out/previews/$1.webp"
}

preview ghost_replay 720 10 60 20 &
preview lap_with_names 540 12 72 12 &
preview forty_launches 540 12 68 24 &
preview upper_bend 540 12 70 24 &
wait
