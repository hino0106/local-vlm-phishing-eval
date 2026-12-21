# Run from the project root using Windows PowerShell 5.1.
# The Windows OCR engine reads only local PNGs and emits flags, never raw text.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$Awaiter = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
                   $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } |
    Select-Object -First 1

function Await-Operation($Operation, [Type]$ResultType) {
    $Task = $Awaiter.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    return $Task.GetAwaiter().GetResult()
}

$Engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $Engine) { throw 'A Windows OCR language pack is required.' }
$FlagPatterns = [ordered]@{
    not_found = '404.{0,20}(not found|error)|page (was )?not found|ページが見つかりません'
    forbidden = '403.{0,20}(forbidden|error)|access denied|request (was )?blocked|アクセスが拒否'
    unavailable = 'website (is )?(currently )?unavailable|cannot (reach|access) this (site|page)|site can.t be reached|サイトにアクセスできません|サーバーエラー|bad gateway'
    parked = 'domain (name )?is for sale|buy this domain|domain parking page|ドメイン.{0,8}販売中'
}
$DataDirectory = 'data'
$ResultDirectory = 'results'
if ($env:PHISH_RUN_NAME) {
    if ($env:PHISH_RUN_NAME -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$') { throw 'Invalid run name.' }
    $DataDirectory = "data/runs/$env:PHISH_RUN_NAME"
    $ResultDirectory = "results/runs/$env:PHISH_RUN_NAME"
}
$Output = @{}
foreach ($Phase in @('pilot', 'evaluation', 'shopping')) {
    $Manifest = "$DataDirectory/processed/$Phase-inputs.json"
    if (-not (Test-Path -LiteralPath $Manifest)) { continue }
    $Inputs = Get-Content -Encoding UTF8 -Raw -LiteralPath $Manifest | ConvertFrom-Json
    $Flags = @()
    $Failures = 0
    foreach ($Entry in $Inputs) {
        $Bytes = [IO.File]::ReadAllBytes((Join-Path (Get-Location) "$DataDirectory/processed/images/$($Entry.id).png"))
        $Stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        try {
            $Writer = New-Object Windows.Storage.Streams.DataWriter($Stream)
            $Writer.WriteBytes($Bytes)
            $null = Await-Operation ($Writer.StoreAsync()) ([uint32])
            $null = $Writer.DetachStream()
            $Writer.Dispose()
            $Stream.Seek(0)
            $Decoder = Await-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($Stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $Bitmap = Await-Operation ($Decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $Result = Await-Operation ($Engine.RecognizeAsync($Bitmap)) ([Windows.Media.Ocr.OcrResult])
                $Found = @($FlagPatterns.Keys | Where-Object { $Result.Text -match $FlagPatterns[$_] })
                if ($Found.Count) { $Flags += [ordered]@{ id = $Entry.id; matches = $Found } }
            } finally {
                $Bitmap.Dispose()
            }
        } catch {
            $Failures++
        } finally {
            $Stream.Dispose()
        }
    }
    $Output[$Phase] = [ordered]@{ checked = $Inputs.Count; flags = $Flags; failures = $Failures }
}
$Output['ocr_language'] = $Engine.RecognizerLanguage.LanguageTag
$null = New-Item -ItemType Directory -Force "$ResultDirectory/private"
$Output | ConvertTo-Json -Depth 7 | Set-Content -Encoding UTF8 "$ResultDirectory/private/error-page-audit.json"
foreach ($Phase in @('pilot', 'evaluation', 'shopping')) {
    if (-not $Output.Contains($Phase)) { continue }
    Write-Output "$Phase checked=$($Output[$Phase].checked) flags=$($Output[$Phase].flags.Count) failures=$($Output[$Phase].failures)"
}
