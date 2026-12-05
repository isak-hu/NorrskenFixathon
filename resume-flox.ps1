Set-Location "C:\Users\hmedi\prog\fixathone\NorrskenFixathon"

$prompt = @"
Continue implementing the animal motion prediction feature
from where you stopped.

Review the existing changes in pix2gps/predict.py,
make_outputs.py, and tests/test_predict.py.

Complete the viewer integration, improve the prediction
pipeline, run relevant tests, and fix any remaining issues.

Preserve existing work. Do not overwrite unrelated changes.
Do not push to GitHub or deploy anything.
Summarize what you completed and what remains.
"@

$log = Join-Path (Get-Location) "codex-auto-log.txt"

& "C:\Users\hmedi\AppData\Local\Microsoft\WinGet\Packages\OpenAI.Codex_Microsoft.Winget.Source_8wekyb3d8bbwe\codex.exe" exec resume 01a243c4-1762-7d23-a8af-b28a478afc0f $prompt *>&1 |
    Out-File -FilePath $log -Encoding utf8

