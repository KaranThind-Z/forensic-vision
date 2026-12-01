$docPath = (Resolve-Path "backend/evaluation/reports/DeepShield_Progress_Report_II.docx").Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($docPath, $false, $true)
    foreach ($p in $doc.Paragraphs) {
        $pg = $p.Range.Information(1)
        if ($pg -ge 5 -and $pg -le 7) {
            $t = $p.Range.Text.Trim()
            if ($t.Length -gt 0) {
                Write-Host ("Page {0}: {1}" -f $pg, $t.Substring(0, [Math]::Min(75, $t.Length)))
            }
        }
    }
    $doc.Close([ref]$false)
} catch {
    Write-Host "ERROR: $_"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
