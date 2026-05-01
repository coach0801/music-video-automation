#!/usr/bin/env bash
# End-to-end demo. Drop a .wav in samples/, then:
#
#   ./samples/run_demo.sh samples/my_song.wav "neon cyberpunk skyline at night"
#
# Uses the stub backends by default so it works on any machine. Override with
# --image-backend flux --video-backend hunyuan once you have a CUDA box.

set -euo pipefail

WAV="${1:-samples/demo.wav}"
VISION="${2:-cinematic dreamlike montage}"

if [[ ! -f "$WAV" ]]; then
  echo "Usage: $0 <wav-path> [\"master vision prompt\"]" >&2
  exit 2
fi

PROJECT_NAME="$(basename "$WAV" .wav)"
PROJECTS_ROOT="projects"

CONFIG_OVERRIDE="$(mktemp --suffix=.yaml)"
cat > "$CONFIG_OVERRIDE" <<EOF
generators:
  image_backend: stub
  video_backend: stub
scenes:
  target_scene_count: 12
  frames_per_scene: 1
  clip_seconds: 3.0
project:
  resolution: [1280, 720]
  fps: 24
EOF

echo "==> Creating project"
python -m mvsuite new "$PROJECT_NAME" --audio "$WAV" --projects-root "$PROJECTS_ROOT" --config "$CONFIG_OVERRIDE"

PROJECT_DIR="$PROJECTS_ROOT/$(echo "$PROJECT_NAME" | tr '[:upper:] ' '[:lower:]-')"

echo "==> Running full pipeline"
python -m mvsuite run "$PROJECT_DIR" --vision "$VISION" --skip-transcription --config "$CONFIG_OVERRIDE"

echo "==> Done. Output:"
ls -lh "$PROJECT_DIR/output/"
