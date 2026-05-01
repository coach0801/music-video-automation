"""Prompt builder for image and motion prompts per Frame.

We aim for prompts that are good *defaults*, not final art direction — the
user is expected to tweak them in the GUI. The defaults blend three sources:

  1. A user-supplied "video vision" master prompt (project-level).
  2. The scene's lyric excerpt (when transcription succeeded).
  3. The scene's structural label (intro/verse/chorus/drop) which maps to a
     pacing + intensity hint.
"""

from __future__ import annotations

from mvsuite.scenes.models import Scene


_LABEL_INTENSITY = {
    "intro": ("ethereal opening shot, soft atmosphere", "very slow drift"),
    "verse": ("intimate detailed vignette", "slow steady push-in"),
    "pre_chorus": ("rising tension, building energy", "gentle accelerating zoom"),
    "chorus": ("epic wide shot, vivid colours, kinetic energy", "sweeping crane motion"),
    "post_chorus": ("aftermath glow, slower release", "drifting parallax"),
    "bridge": ("contemplative mood shift, contrasting palette", "slow rotating dolly"),
    "drop": ("explosive impact, lens flare, rapid motion", "fast camera shake and zoom out"),
    "breakdown": ("stripped back, minimalist composition", "static with subtle drift"),
    "outro": ("fading reflective scene, warm tones", "slow pull-back to wide"),
    "song": ("evocative cinematic frame", "smooth camera move"),
}


def build_default_prompts(
    scene: Scene,
    *,
    master_vision: str,
    style_suffix: str,
    negative: str,
    default_motion: str,
) -> None:
    """Populate prompt fields on every Frame in the scene that's still empty."""
    label_root = scene.label.split("_")[0] if scene.label else "song"
    look, motion = _LABEL_INTENSITY.get(label_root, _LABEL_INTENSITY["song"])

    base_image = ", ".join(part for part in (
        master_vision.strip(),
        look,
        scene.lyric_excerpt.strip(),
        style_suffix.strip(),
    ) if part)
    motion_hint = motion if motion else default_motion

    for i, frame in enumerate(scene.frames):
        if not frame.image_prompt:
            # Slight per-frame variation so a scene with multiple frames doesn't
            # produce identical-looking clips.
            frame.image_prompt = base_image + (
                f", continuation shot {i + 1} of {len(scene.frames)}" if len(scene.frames) > 1 else ""
            )
        if not frame.motion_prompt:
            frame.motion_prompt = motion_hint
        if not frame.negative_prompt:
            frame.negative_prompt = negative
