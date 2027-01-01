param(
    [switch]$Silent,
    [switch]$Yes,
    [switch]$Resume,
    [string]$InstallDir = "",
    [string]$Version = ""
)
$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
$py = Join-Path $InstallDir ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    throw "Python environment not found in $InstallDir. Download the release zip and follow the manual update instructions in README.md."
}

# Download the newest updater first, so this also upgrades an older installation.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$temp = Join-Path ([IO.Path]::GetTempPath()) ("rl-freestyle-bootstrap-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    if ($Version -ne "") {
        $tag = $Version
        if (-not $tag.StartsWith("v")) { $tag = "v" + $tag }
    } else {
        try {
            $release = Invoke-RestMethod -UseBasicParsing -Headers @{ "User-Agent" = "rl-freestyle-bot-updater" } -Uri "https://api.github.com/repos/fleu0411/rl-freestyle-bot/releases/latest"
            $tag = $release.tag_name
        } catch {
            $req = [Net.HttpWebRequest]::Create("https://github.com/fleu0411/rl-freestyle-bot/releases/latest")
            $req.UserAgent = "rl-freestyle-bot-updater"
            $resp = $req.GetResponse()
            $tag = $resp.ResponseUri.AbsoluteUri.TrimEnd('/').Split('/')[-1]
            $resp.Close()
        }
    }
    $zip = Join-Path $temp "release.zip"
    Invoke-WebRequest -UseBasicParsing -Headers @{ "User-Agent" = "rl-freestyle-bot-updater" } -Uri "https://github.com/fleu0411/rl-freestyle-bot/releases/download/$tag/rl-freestyle-bot-$tag.zip" -OutFile $zip
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $temp "extracted") -Force
    $newRoot = Join-Path $temp "extracted\rl-freestyle-bot"
    $script = Join-Path $newRoot "scripts\update.py"
    if (-not (Test-Path -LiteralPath $script)) { throw "The downloaded release does not contain the updater." }
    $updateArgs = @("-u", $script, "--root", $InstallDir, "--archive", $zip, "--version", $tag)
    if ($Silent -or $Yes) { $updateArgs += "--yes" }
    if ($Resume) { $updateArgs += "--resume" }
    & $py @updateArgs
    $code = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue
}
exit $code
