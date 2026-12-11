$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$srcPath = Join-Path $root 'assets\chassis_master.jpg'
$assetsDir = Join-Path $root 'assets'

$src = [System.Drawing.Bitmap]::FromFile($srcPath)
$W = $src.Width
$H = $src.Height

function Save-CircleSprite {
    param(
        [double]$cxPct,
        [double]$cyPct,
        [int]$diameterPx,
        [string]$outFile
    )
    $cx = [int][Math]::Round($W * $cxPct / 100.0)
    $cy = [int][Math]::Round($H * $cyPct / 100.0)
    $r = $diameterPx / 2.0
    $x0 = $cx - [int][Math]::Floor($r)
    $y0 = $cy - [int][Math]::Floor($r)

    $out = New-Object System.Drawing.Bitmap($diameterPx, $diameterPx, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $center = ($diameterPx - 1) / 2.0

    for ($y = 0; $y -lt $diameterPx; $y++) {
        for ($x = 0; $x -lt $diameterPx; $x++) {
            $dx = $x - $center
            $dy = $y - $center
            $dist = [Math]::Sqrt($dx * $dx + $dy * $dy)
            if ($dist -le ($r - 0.5)) {
                $px = $src.GetPixel($x0 + $x, $y0 + $y)
                # Smooth 1.2px anti-aliased edge
                $edge = ($r - 0.5) - $dist
                $alpha = if ($edge -lt 1.2) { [int][Math]::Max(0, [Math]::Min(255, ($edge / 1.2) * 255)) } else { 255 }
                $out.SetPixel($x, $y, [System.Drawing.Color]::FromArgb($alpha, $px.R, $px.G, $px.B))
            } else {
                $out.SetPixel($x, $y, [System.Drawing.Color]::FromArgb(0, 0, 0, 0))
            }
        }
    }

    $out.Save($outFile, [System.Drawing.Imaging.ImageFormat]::Png)
    $out.Dispose()
}

function Save-RectSprite {
    param(
        [double]$xPct,
        [double]$yPct,
        [double]$wPct,
        [double]$hPct,
        [string]$outFile
    )
    $x0 = [int][Math]::Round($W * $xPct / 100.0)
    $y0 = [int][Math]::Round($H * $yPct / 100.0)
    $rw = [int][Math]::Round($W * $wPct / 100.0)
    $rh = [int][Math]::Round($H * $hPct / 100.0)

    $out = New-Object System.Drawing.Bitmap($rw, $rh, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($out)
    $g.DrawImage($src, (New-Object System.Drawing.Rectangle(0, 0, $rw, $rh)), (New-Object System.Drawing.Rectangle($x0, $y0, $rw, $rh)), [System.Drawing.GraphicsUnit]::Pixel)
    $g.Dispose()
    $out.Save($outFile, [System.Drawing.Imaging.ImageFormat]::Png)
    $out.Dispose()
}

Save-CircleSprite -cxPct 50.0 -cyPct 72.0 -diameterPx 54 -outFile (Join-Path $assetsDir 'knob_cap.png')
Save-CircleSprite -cxPct 74.2 -cyPct 29.0 -diameterPx 82 -outFile (Join-Path $assetsDir 'generate_dial.png')
Save-CircleSprite -cxPct 25.4 -cyPct 72.0 -diameterPx 52 -outFile (Join-Path $assetsDir 'btn_play.png')
Save-CircleSprite -cxPct 32.2 -cyPct 72.0 -diameterPx 52 -outFile (Join-Path $assetsDir 'btn_ab.png')
Save-RectSprite -xPct 65.2 -yPct 70.0 -wPct 5.1 -hPct 4.2 -outFile (Join-Path $assetsDir 'btn_export.png')

$src.Dispose()
Write-Output 'All sprites extracted cleanly.'
