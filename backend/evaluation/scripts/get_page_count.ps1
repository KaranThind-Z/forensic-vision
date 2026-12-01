$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $docPath = (Resolve-Path "Project_Report_II_DeepShield_Forensic_Vision.docx").Path
    $doc = $word.Documents.Open($docPath, $false, $true)
    $pages = $doc.ComputeStatistics(2)
    Write-Host "RENDERED_PAGE_COUNT: $pages"
    $doc.Close([ref]$false)
}
catch {
    Write-Host "Error: $_"
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
