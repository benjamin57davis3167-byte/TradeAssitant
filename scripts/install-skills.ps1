# Copy every skill (folders containing SKILL.md) from skills/* submodules into ~/.claude/skills.
# Existing skills with the same name are replaced. Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/install-skills.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
git -C $root submodule update --init --recursive
$dest = Join-Path $HOME ".claude\skills"
New-Item -ItemType Directory -Force $dest | Out-Null
$n = 0
Get-ChildItem -Path (Join-Path $root "skills") -Recurse -Filter SKILL.md | ForEach-Object {
    $src = $_.Directory
    $target = Join-Path $dest $src.Name
    if (Test-Path $target) { Remove-Item -Recurse -Force $target }
    Copy-Item -Recurse $src.FullName $target
    $n++
}
Write-Output "Đã cài $n skill vào $dest"
