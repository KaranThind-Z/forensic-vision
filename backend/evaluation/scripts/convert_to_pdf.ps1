$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0

try {
    $docPath = (Resolve-Path "Project_Report_II_DeepShield_Forensic_Vision.docx").Path
    $doc = $word.Documents.Open($docPath, $false, $true) # Open read-only
    
    # Update fields
    try { $doc.Fields.Update() } catch {}
    
    $pages = $doc.ComputeStatistics(2)
    Write-Host "EXACT_WORD_PAGE_COUNT: $pages"
    
    $pdfPath = Join-Path (Get-Location).Path "Project_Report_II_DeepShield_Forensic_Vision.pdf"
    # ExportAsFixedFormat: 17 is wdExportFormatPDF
    $doc.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 1, 1, 0, $true, $true, 0, $true, $true, $false)
    $doc.Close([ref]$false)
    Write-Host "PDF_EXPORTED_SUCCESSFULLY: $pdfPath"
}
catch {
    Write-Host "Error during export: $_"
}
finally {
    $word.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
