$ErrorActionPreference = 'Stop'

$imageDirectory = Join-Path (Get-Location).Path 'docs\images'
$outputPath = Join-Path $imageDirectory '图4-2_多目标航迹生命周期状态转换_可编辑.pptx'

function Convert-HexToOfficeRgb([string]$hex) {
    $value = $hex.TrimStart('#')
    $r = [Convert]::ToInt32($value.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($value.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($value.Substring(4, 2), 16)
    return $r + 256 * $g + 65536 * $b
}

function Add-State {
    param(
        $Slide, [string]$Name,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Title, [string]$Detail,
        [string]$Fill, [string]$Line
    )
    $shape = $Slide.Shapes.AddShape(5, $X, $Y, $W, $H)
    $shape.Name = $Name
    $shape.Fill.ForeColor.RGB = Convert-HexToOfficeRgb $Fill
    $shape.Fill.Solid()
    $shape.Line.ForeColor.RGB = Convert-HexToOfficeRgb $Line
    $shape.Line.Weight = 1.8
    $shape.TextFrame.MarginLeft = 5
    $shape.TextFrame.MarginRight = 5
    $shape.TextFrame.MarginTop = 7
    $shape.TextFrame.MarginBottom = 4
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.TextRange.Text = "$Title`n$Detail"
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Color.RGB = Convert-HexToOfficeRgb '#172033'
    $shape.TextFrame.TextRange.Paragraphs(1).Font.Size = 19
    $shape.TextFrame.TextRange.Paragraphs(1).Font.Bold = -1
    $shape.TextFrame.TextRange.Paragraphs(2).Font.Size = 11
    $shape.TextFrame.TextRange.Paragraphs(2).Font.Bold = 0
    $shape.TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = Convert-HexToOfficeRgb '#475569'
    return $shape
}

function Add-Label {
    param(
        $Slide, [string]$Name,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Text, [string]$Color = '#334155',
        [double]$FontSize = 10.5, [bool]$Border = $false
    )
    $shape = $Slide.Shapes.AddTextbox(1, $X, $Y, $W, $H)
    $shape.Name = $Name
    $shape.Fill.Visible = -1
    $shape.Fill.ForeColor.RGB = Convert-HexToOfficeRgb '#FFFFFF'
    $shape.Fill.Transparency = 0.05
    $shape.Line.Visible = if ($Border) { -1 } else { 0 }
    if ($Border) {
        $shape.Line.ForeColor.RGB = Convert-HexToOfficeRgb '#CBD5E1'
        $shape.Line.Weight = 1.0
    }
    $shape.TextFrame.MarginLeft = 3
    $shape.TextFrame.MarginRight = 3
    $shape.TextFrame.MarginTop = 1
    $shape.TextFrame.MarginBottom = 1
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = -1
    $shape.TextFrame.TextRange.Font.Color.RGB = Convert-HexToOfficeRgb $Color
    return $shape
}

function Add-Arrow {
    param(
        $Slide, [string]$Name,
        [double]$X1, [double]$Y1, [double]$X2, [double]$Y2,
        [string]$Color = '#334155', [bool]$Dashed = $false,
        [bool]$Arrowhead = $true, [int]$ConnectorType = 1
    )
    $line = $Slide.Shapes.AddConnector($ConnectorType, $X1, $Y1, $X2, $Y2)
    $line.Name = $Name
    $line.Line.ForeColor.RGB = Convert-HexToOfficeRgb $Color
    $line.Line.Weight = 1.7
    if ($Dashed) { $line.Line.DashStyle = 4 }
    if ($Arrowhead) { $line.Line.EndArrowheadStyle = 3 }
    $line.ZOrder(1)
    return $line
}

$powerPoint = $null
$presentation = $null
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $powerPoint.Visible = -1
    $presentation = $powerPoint.Presentations.Add()
    $presentation.PageSetup.SlideWidth = 960
    $presentation.PageSetup.SlideHeight = 520
    $slide = $presentation.Slides.Add(1, 12)

    $candidate = Add-State $slide '候选状态' 85 105 175 82 '候选' '累积观测并执行确认' '#F1F5F9' '#64748B'
    $tracking = Add-State $slide '跟踪状态' 390 105 175 82 '跟踪' '双状态预测与融合更新' '#EAF3FF' '#3979BD'
    $coasting = Add-State $slide '滑行状态' 695 105 175 82 '滑行' '仅预测并增大不确定性' '#FFF4DF' '#C47A19'

    $exitState = Add-State $slide '退出状态' 85 330 175 82 '退出' '停止更新并归档航迹' '#F1F5F9' '#64748B'
    $reacquire = Add-State $slide '重捕获状态' 390 330 175 82 '重捕获' '重新关联并连续确认' '#EAF8F0' '#3A8F66'
    $lost = Add-State $slide '丢失状态' 695 330 175 82 '丢失' '扩大搜索并等待观测' '#FFF0F0' '#B84A4A'

    $start = $slide.Shapes.AddShape(9, 25, 137, 22, 22)
    $start.Name = '初始节点'
    $start.Fill.ForeColor.RGB = Convert-HexToOfficeRgb '#334155'
    $start.Fill.Solid()
    $start.Line.Visible = 0

    Add-Arrow $slide '初始定轨到候选' 47 148 85 148 | Out-Null
    Add-Label $slide '初始定轨标签' 5 95 78 40 "初始定轨`n形成可行初值" '#334155' 10 | Out-Null

    Add-Arrow $slide '候选到跟踪' 260 146 390 146 '#3979BD' | Out-Null
    Add-Label $slide '航迹确认标签' 270 116 110 24 '连续命中并通过确认' '#3979BD' 10.2 | Out-Null

    Add-Arrow $slide '跟踪到滑行' 565 146 695 146 '#C47A19' | Out-Null
    Add-Label $slide '短时缺测标签' 572 116 116 24 '短时缺测 / 遮挡 / 质量异常' '#A56512' 9.7 | Out-Null

    Add-Arrow $slide '滑行到丢失' 782.5 187 782.5 330 '#B84A4A' | Out-Null
    Add-Label $slide '滑行转丢失标签' 790 245 140 30 '缺测时间或协方差超限' '#A33E3E' 10 | Out-Null

    Add-Arrow $slide '滑行恢复跟踪' 735 105 520 105 '#3A8F66' $false $true 3 | Out-Null
    Add-Label $slide '有效观测恢复标签' 590 57 115 24 '有效观测恢复' '#2F7A56' 10.5 | Out-Null

    Add-Arrow $slide '丢失到重捕获' 695 360 565 360 '#3A8F66' | Out-Null
    Add-Label $slide '重新关联标签' 574 332 112 24 '重新关联且满足一致性' '#2F7A56' 9.8 | Out-Null

    Add-Arrow $slide '重捕获到跟踪' 477.5 330 477.5 187 '#3A8F66' | Out-Null
    Add-Label $slide '重捕获确认标签' 486 248 90 22 '连续确认通过' '#2F7A56' 10 | Out-Null

    Add-Arrow $slide '重捕获失败返回丢失' 565 389 695 389 '#B84A4A' $true | Out-Null
    Add-Label $slide '确认失败标签' 605 391 52 18 '确认失败' '#A33E3E' 9.5 | Out-Null

    Add-Arrow $slide '候选确认失败到退出' 172.5 187 172.5 330 '#64748B' $true | Out-Null
    Add-Label $slide '候选退出标签' 92 248 160 24 '确认失败或约束不满足' '#526174' 10 | Out-Null

    Add-Arrow $slide '丢失退出段1' 782.5 412 782.5 444 '#64748B' $true $false | Out-Null
    Add-Arrow $slide '丢失退出段2' 782.5 444 215 444 '#64748B' $true $false | Out-Null
    Add-Arrow $slide '丢失退出段3' 215 444 215 412 '#64748B' $true | Out-Null
    Add-Label $slide '最大保持时间标签' 415 430 160 22 '超过最大保持时间' '#526174' 10 | Out-Null

    $note = Add-Label $slide '生命周期约束说明' 275 472 570 34 '滑行和丢失阶段不构造虚假观测；轨道状态失去物理合理性时直接退出' '#475569' 10.5 $true
    $note.Fill.ForeColor.RGB = Convert-HexToOfficeRgb '#F8FAFC'

    $presentation.SaveAs($outputPath, 24)
}
finally {
    if ($presentation -ne $null) { $presentation.Close() }
    if ($powerPoint -ne $null) { $powerPoint.Quit() }
    if ($presentation -ne $null) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($presentation) }
    if ($powerPoint -ne $null) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}

Get-Item -LiteralPath $outputPath | Select-Object FullName, Length, LastWriteTime
