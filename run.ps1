# Windows launcher. Same commands as run.sh:
#
#   .\run.ps1 build                     build the image (once, ~10 min)
#   .\run.ps1 download-models           fetch the trained weights into models\
#   .\run.ps1 list                      list models and groups
#   .\run.ps1 evaluate <models|groups>  evaluate (add --quick for 7 configs instead of 38)
#   .\run.ps1 train <models|groups>     train with the thesis protocol, then evaluate
#   .\run.ps1 demo <model>              replay in the browser at http://localhost:8080
#   .\run.ps1 shell                     bash inside the container
#
# With Docker Desktop, docker is called directly. If docker is only installed
# inside WSL, the command is forwarded to run.sh in WSL.

$ErrorActionPreference = "Stop"
$Image = if ($env:IMAGE) { $env:IMAGE } else { "traffic-signal-control" }
Set-Location $PSScriptRoot

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
        wsl.exe bash ./run.sh @args
        exit $LASTEXITCODE
    }
    Write-Error "Docker not found. Install Docker Desktop (or Docker inside WSL)."
    exit 1
}

$Command = if ($args.Count -gt 0) { $args[0] } else { "" }

if ($Command -eq "build") {
    if (Test-Path .git) { git submodule update --init --recursive }
    if (-not (Test-Path CityFlow\setup.py)) {
        Write-Error "CityFlow\ is empty: clone with --recursive or run 'git submodule update --init --recursive'."
        exit 1
    }
    docker build -t $Image .
    exit $LASTEXITCODE
}

docker image inspect $Image *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker image '$Image' not found: run '.\run.ps1 build' first."
    exit 1
}

$DockerArgs = @("run", "--rm", "-it", "-v", "${PWD}:/workspace", "-w", "/workspace")

if ($Command -eq "shell") {
    docker @DockerArgs $Image bash
    exit $LASTEXITCODE
}

if ($Command -eq "demo") {
    $Port = 8080
    $i = [array]::IndexOf($args, "--port")
    if ($i -ge 0 -and $i + 1 -lt $args.Count) { $Port = $args[$i + 1] }
    $DockerArgs += @("-p", "${Port}:${Port}")
}

docker @DockerArgs $Image python scripts/main.py @args
exit $LASTEXITCODE
