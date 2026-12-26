$ErrorActionPreference = 'Stop'

$imageDirectory = Join-Path (Get-Location).Path 'docs\images'
$outputPath = Join-Path $imageDirectory '图4-1_单星双状态多模态融合总体流程_可编辑.pptx'

function Convert-HexToOfficeRgb([string]$hex) {
    $value = $hex.TrimStart('#')
    $r = [Convert]::ToInt32($value.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($value.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($value.Substring(4, 2), 16)
    return $r + 256 * $g + 65536 * $b
}

function Add-Box {
    param(
        $Slide, [string]$Name,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Text, [string]$Fill, [string]$Line,
        [double]$FontSize = 15, [bool]$Bold = $true,
        [double]$Radius = 0.08
    )
    $shape = $Slide.Shapes.AddShape(5, $X, $Y, $W, $H)
    $shape.Name = $Name
    $shape.Fill.ForeColor.RGB = Convert-HexToOfficeRgb $Fill
    $shape.Fill.Solid()
    $shape.Line.ForeColor.RGB = Convert-HexToOfficeRgb $Line
    $shape.Line.Weight = 1.6
    $shape.TextFrame.MarginLeft = 5
    $shape.TextFrame.MarginRight = 5
    $shape.TextFrame.MarginTop = 2
    $shape.TextFrame.MarginBottom = 2
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = if ($Bold) { -1 } else { 0 }
    $shape.TextFrame.TextRange.Font.Color.RGB = Convert-HexToOfficeRgb '#172033'
    return $shape
}

function Add-Text {
    param(
        $Slide, [string]$Name,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Text, [double]$FontSize = 15, [bool]$Bold = $true
    )
    $shape = $Slide.Shapes.AddTextbox(1, $X, $Y, $W, $H)
    $shape.Name = $Name
    $shape.TextFrame.MarginLeft = 0
    $shape.TextFrame.MarginRight = 0
    $shape.TextFrame.MarginTop = 0
    $shape.TextFrame.MarginBottom = 0
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = if ($Bold) { -1 } else { 0 }
    $shape.TextFrame.TextRange.Font.Color.RGB = Convert-HexToOfficeRgb '#172033'
    return $shape
}

function Add-Arrow {
    param(
        $Slide, [string]$Name,
        [double]$X1, [double]$Y1, [double]$X2, [double]$Y2,
        [string]$Color = '#334155', [bool]$Dashed = $false,
        [bool]$Arrowhead = $true, [double]$Weight = 1.5
    )
    $line = $Slide.Shapes.AddConnector(1, $X1, $Y1, $X2, $Y2)
    $line.Name = $Name
    $line.Line.ForeColor.RGB = Convert-HexToOfficeRgb $Color
    $line.Line.Weight = $Weight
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
    $presentation.PageSetup.SlideHeight = 660
    $slide = $presentation.Slides.Add(1, 12)

    $probFill = '#EAF3FF'; $probLine = '#3979BD'
    $cannFill = '#F4ECFF'; $cannLine = '#8557B5'
    $obsFill = '#EAF8F0'; $obsLine = '#3A8F66'
    $fusionFill = '#FFF4DF'; $fusionLine = '#C47A19'
    $neutralFill = '#F5F7FA'; $neutralLine = '#64748B'

    # Previous-state group.
    $group = Add-Box $slide '上一时刻状态分组' 190 10 580 78 '' $neutralFill $neutralLine 15 $true
    $title = Add-Text $slide '分组标题' 275 14 410 24 '已确认航迹的上一时刻状态' 16 $true
    $previousProb = Add-Box $slide '上一时刻概率状态' 215 43 150 28 '概率状态' $probFill $probLine 12 $true
    $previousCann = Add-Box $slide '上一时刻类脑状态' 405 43 150 28 '类脑导航状态' $cannFill $cannLine 12 $true
    $previousTrack = Add-Box $slide '上一时刻航迹信息' 595 43 150 28 '航迹信息' $neutralFill $neutralLine 12 $true

    # Three parallel inputs and predictions.
    $dynamics = Add-Box $slide '轨道动力学预测' 35 120 220 58 '轨道动力学预测' $probFill $probLine 16 $true
    $path = Add-Box $slide 'CANN路径积分' 370 120 220 58 "运动增量驱动的`nCANN路径积分" $cannFill $cannLine 14 $true
    $observations = Add-Box $slide '三模态标准量测' 705 120 220 58 "雷达 / 红外 / 光学`n标准量测" $obsFill $obsLine 14 $true

    $predictedProb = Add-Box $slide '概率预测状态及协方差' 35 215 220 58 "概率预测状态`n及协方差" $probFill $probLine 14 $true
    $predictedCann = Add-Box $slide '类脑预测活动' 370 215 220 58 "类脑预测活动`n及连续性表征" $cannFill $cannLine 14 $true
    $frontCheck = Add-Box $slide '前端质量及时效检查' 705 215 220 58 "前端质量与`n时效性检查" $obsFill $obsLine 14 $true

    # Evaluation, update and posterior.
    $evaluation = Add-Box $slide '多模态观测质量评价' 270 310 420 62 "统计残差 / NIS  +  类脑连续性`n多模态观测质量评价" $fusionFill $fusionLine 15 $true
    $update = Add-Box $slide '滤波与融合更新' 270 405 420 55 '单模态滤波 / 联合更新 / 多模态融合' $fusionFill $fusionLine 15 $true
    $posterior = Add-Box $slide '融合概率后验' 350 495 260 48 '融合概率后验' $probFill $probLine 16 $true

    # Outputs and next-cycle states.
    $report = Add-Box $slide '状态输出与节点报告' 25 585 275 60 "状态 / 协方差 / 派生加速度`n航迹更新与节点报告" $neutralFill $neutralLine 13 $true
    $nextProb = Add-Box $slide '下一时刻概率状态' 342.5 585 275 60 '下一时刻概率状态' $probFill $probLine 14 $true
    $nextCann = Add-Box $slide '下一时刻类脑状态' 660 585 275 60 "可信后验软锚定`n下一时刻类脑状态" $cannFill $cannLine 13 $true

    # Main forward arrows.
    Add-Arrow $slide '概率状态到动力学预测' 290 71 145 120 | Out-Null
    Add-Arrow $slide '类脑状态到路径积分' 480 71 480 120 | Out-Null
    Add-Arrow $slide '动力学预测到概率预测' 145 178 145 215 | Out-Null
    Add-Arrow $slide '运动增量到路径积分' 255 149 370 149 '#64748B' $true | Out-Null
    Add-Arrow $slide '路径积分到类脑预测' 480 178 480 215 | Out-Null
    Add-Arrow $slide '标准量测到前端检查' 815 178 815 215 | Out-Null

    Add-Arrow $slide '概率预测到质量评价' 145 273 350 310 | Out-Null
    Add-Arrow $slide '类脑预测到质量评价' 480 273 480 310 | Out-Null
    Add-Arrow $slide '前端检查到质量评价' 815 273 610 310 | Out-Null
    Add-Arrow $slide '质量评价到融合更新' 480 372 480 405 | Out-Null
    Add-Arrow $slide '概率预测到融合更新' 255 244 270 432 $probLine $false | Out-Null
    Add-Arrow $slide '融合更新到后验' 480 460 480 495 | Out-Null

    Add-Arrow $slide '后验到状态报告' 350 519 162.5 585 | Out-Null
    Add-Arrow $slide '后验到下一概率状态' 480 543 480 585 | Out-Null
    Add-Arrow $slide '后验到软锚定' 610 519 797.5 585 $cannLine | Out-Null

    # Editable outer feedback paths. Only the last segment carries an arrowhead.
    Add-Arrow $slide '概率反馈段1' 480 645 480 655 $probLine $true $false | Out-Null
    Add-Arrow $slide '概率反馈段2' 480 655 10 655 $probLine $true $false | Out-Null
    Add-Arrow $slide '概率反馈段3' 10 655 10 48 $probLine $true $false | Out-Null
    Add-Arrow $slide '概率反馈段4' 10 48 190 48 $probLine $true $true | Out-Null

    Add-Arrow $slide '类脑反馈段1' 797.5 645 797.5 655 $cannLine $true $false | Out-Null
    Add-Arrow $slide '类脑反馈段2' 797.5 655 950 655 $cannLine $true $false | Out-Null
    Add-Arrow $slide '类脑反馈段3' 950 655 950 48 $cannLine $true $false | Out-Null
    Add-Arrow $slide '类脑反馈段4' 950 48 770 48 $cannLine $true $true | Out-Null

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
