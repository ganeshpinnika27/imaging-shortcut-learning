#!/usr/bin/env bash
# Download the two public image datasets.
#
#   bash scripts/00_download.sh          # both datasets, about 9 GB
#   bash scripts/00_download.sh pcam     # cancer histopathology only
#   bash scripts/00_download.sh plant    # plant disease only
#
# PatchCamelyon (PCam): 327,680 lymph node histopathology patches, 96x96 px,
#   labelled for metastatic tissue. The metadata CSVs carry the source whole
#   slide image for every patch, which is what the slide-level split needs.
#   Veeling et al. 2018, https://doi.org/10.5281/zenodo.2546921
#
# PlantVillage: 54,305 leaf photographs across 38 crop and disease classes.
#   Hughes and Salathe 2015, https://doi.org/10.17632/tywbtsjrjv.1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
WHICH="${1:-all}"

ZENODO="https://zenodo.org/records/2546921/files"
MENDELEY="https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"

fetch() { # url dest
  if [[ -s "$2" ]]; then echo "  have $(basename "$2")"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "  fetching $(basename "$2")"
  curl -fL --retry 5 --retry-delay 5 --speed-time 180 --speed-limit 2048 \
       --progress-bar -o "$2.part" "$1"
  mv "$2.part" "$2"
}

download_pcam() {
  echo "[PCam] histopathology patches, about 8 GB"
  local d="$RAW/pcam"
  for split in train valid test; do
    fetch "$ZENODO/camelyonpatch_level_2_split_${split}_x.h5.gz?download=1" "$d/${split}_x.h5.gz"
    fetch "$ZENODO/camelyonpatch_level_2_split_${split}_y.h5.gz?download=1" "$d/${split}_y.h5.gz"
    fetch "$ZENODO/camelyonpatch_level_2_split_${split}_meta.csv?download=1"  "$d/${split}_meta.csv"
  done
  # h5py cannot read a gzipped file directly, so unpack once and keep the
  # archives out of the way.
  for f in "$d"/*.h5.gz; do
    local out="${f%.gz}"
    if [[ ! -s "$out" ]]; then
      echo "  unpacking $(basename "$f")"
      gzip -dc "$f" > "$out.part" && mv "$out.part" "$out"
    fi
  done
  echo "  PCam ready: $(du -sh "$d" | cut -f1)"
}

download_plant() {
  echo "[PlantVillage] leaf images, about 850 MB"
  local d="$RAW/plantvillage"
  fetch "$MENDELEY" "$d/plantvillage.zip"
  if [[ ! -d "$d/extracted" ]]; then
    echo "  extracting"
    mkdir -p "$d/extracted"
    unzip -q "$d/plantvillage.zip" -d "$d/extracted"
  fi
  echo "  PlantVillage ready: $(du -sh "$d/extracted" | cut -f1)"
  find "$d/extracted" -maxdepth 2 -type d | head -5
}

case "$WHICH" in
  all)   download_pcam; download_plant ;;
  pcam)  download_pcam ;;
  plant) download_plant ;;
  *) echo "usage: $0 [all|pcam|plant]" >&2; exit 1 ;;
esac

echo "done"
