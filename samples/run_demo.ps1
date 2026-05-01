param(
    [Parameter(Mandatory=$true)][string]$Wav,
    [string]$Vision = "cinematic dreamlike montage"
)

$ErrorActionPreference = "Stop"

$projectName = [System.IO.Path]::GetFileNameWithoutExtension($Wav)
$projectsRoot = "projects"

$configOverride = New-TemporaryFile
Rename-Item $configOverride ($configOverride.FullName + ".yaml") -Force
$configOverride = "$($configOverride.FullName).yaml"

@"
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
"@ | Out-File -FilePath $configOverride -Encoding utf8

Write-Host "==> Creating project"
python -m mvsuite new "$projectName" --audio "$Wav" --projects-root $projectsRoot --config $configOverride

$slug = ($projectName -replace "[^a-zA-Z0-9._-]+", "-").ToLower()
$projectDir = Join-Path $projectsRoot $slug

Write-Host "==> Running full pipeline"
python -m mvsuite run $projectDir --vision $Vision --skip-transcription --config $configOverride

Write-Host "==> Done. Output:"
Get-ChildItem (Join-Path $projectDir "output")
