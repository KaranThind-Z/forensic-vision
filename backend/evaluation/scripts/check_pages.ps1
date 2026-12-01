$docPath = (Resolve-Path "backend/evaluation/reports/DeepShield_Progress_Report_II.docx").Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($docPath, $false, $true)
    $pages = $doc.ComputeStatistics(2)
    Write-Host "REAL_WORD_PAGE_COUNT=$pages"
    $doc.Close([ref]$false)
} catch {
    Write-Host "ERROR: $_"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
