$ErrorActionPreference = 'Stop'

function Get-RgbValue {
    param([string]$Hex)
    $value = $Hex.TrimStart('#')
    $r = [Convert]::ToInt32($value.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($value.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($value.Substring(4, 2), 16)
    return $r + 256 * $g + 65536 * $b
}

function Add-TextBox {
    param(
        $Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
        [string]$Text, [float]$FontSize = 18, [bool]$Bold = $true,
        [string]$Color = '#172033'
    )
    $shape = $Slide.Shapes.AddTextbox(1, $Left, $Top, $Width, $Height)
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = $(if ($Bold) { -1 } else { 0 })
    $shape.TextFrame.TextRange.Font.Color.RGB = Get-RgbValue $Color
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.WordWrap = -1
    $shape.TextFrame.MarginLeft = 2
    $shape.TextFrame.MarginRight = 2
    $shape.TextFrame.MarginTop = 1
    $shape.TextFrame.MarginBottom = 1
    return $shape
}

function Add-RoundedBox {
    param(
        $Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
        [string]$Text, [string]$FillColor, [float]$FontSize = 17,
        [string]$LineColor = '#64748b'
    )
    $shape = $Slide.Shapes.AddShape(5, $Left, $Top, $Width, $Height)
    $shape.Fill.ForeColor.RGB = Get-RgbValue $FillColor
    $shape.Line.ForeColor.RGB = Get-RgbValue $LineColor
    $shape.Line.Weight = 1.5
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = -1
    $shape.TextFrame.TextRange.Font.Color.RGB = Get-RgbValue '#172033'
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.WordWrap = -1
    $shape.TextFrame.MarginLeft = 4
    $shape.TextFrame.MarginRight = 4
    $shape.TextFrame.MarginTop = 2
    $shape.TextFrame.MarginBottom = 2
    return $shape
}

function Add-GroupPanel {
    param(
        $Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
        [string]$Title, [string]$FillColor, [float]$TitleSize = 19
    )
    $panel = $Slide.Shapes.AddShape(5, $Left, $Top, $Width, $Height)
    $panel.Fill.ForeColor.RGB = Get-RgbValue $FillColor
    $panel.Line.ForeColor.RGB = Get-RgbValue '#94a3b8'
    $panel.Line.Weight = 1.5
    $null = Add-TextBox $Slide ($Left + 4) ($Top + 7) ($Width - 8) 35 $Title $TitleSize $true '#1e3a5f'
    return $panel
}

function Add-Arrow {
    param($Slide, [float]$X1, [float]$Y1, [float]$X2, [float]$Y2)
    $line = $Slide.Shapes.AddLine($X1, $Y1, $X2, $Y2)
    $line.Line.ForeColor.RGB = Get-RgbValue '#334155'
    $line.Line.Weight = 1.8
    $line.Line.EndArrowheadStyle = 3
    return $line
}

function Add-PlainLine {
    param($Slide, [float]$X1, [float]$Y1, [float]$X2, [float]$Y2)
    $line = $Slide.Shapes.AddLine($X1, $Y1, $X2, $Y2)
    $line.Line.ForeColor.RGB = Get-RgbValue '#334155'
    $line.Line.Weight = 1.8
    return $line
}

function Add-ProcessCard {
    param(
        $Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
        [string]$Title, [string]$Item1, [string]$Item2,
        [string]$PanelFill, [string]$ItemFill
    )
    $null = Add-GroupPanel $Slide $Left $Top $Width $Height $Title $PanelFill 16
    $null = Add-RoundedBox $Slide ($Left + 10) ($Top + 54) ($Width - 20) 52 $Item1 $ItemFill 14.5
    $null = Add-RoundedBox $Slide ($Left + 10) ($Top + 118) ($Width - 20) 52 $Item2 $ItemFill 14.5
}

$outputDirectory = if ($env:CH3_PPT_OUTPUT_DIR) {
    $env:CH3_PPT_OUTPUT_DIR
} else {
    $PSScriptRoot
}
$output = Join-Path $outputDirectory '第三章图3-1与图3-2_可编辑版.pptx'
$powerPoint = $null
$presentation = $null

try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $presentation = $powerPoint.Presentations.Add()
    $presentation.PageSetup.SlideWidth = 960
    $presentation.PageSetup.SlideHeight = 540

    # Slide 1: overall modeling process.
    $slide = $presentation.Slides.Add(1, 12)
    $null = Add-TextBox $slide 110 8 740 45 '场景、动力学与三模态观测总体建模过程' 25 $true

    $null = Add-GroupPanel $slide 18 68 285 430 '状态与场景基础' '#f4f8fc' 20
    $null = Add-GroupPanel $slide 335 68 245 430 '观测条件建立' '#f4faf6' 20
    $null = Add-GroupPanel $slide 612 68 330 430 '三模态观测形成' '#faf6fd' 20

    $null = Add-RoundedBox $slide 48 145 225 68 "状态、坐标系`n与时间基准定义" '#eaf2fb' 17
    $null = Add-RoundedBox $slide 48 270 225 68 "轨道动力学建模`n与状态传播" '#eaf2fb' 17
    $null = Add-RoundedBox $slide 48 395 225 68 '星群任务场景构建' '#eaf2fb' 17
    $null = Add-Arrow $slide 160.5 213 160.5 270
    $null = Add-Arrow $slide 160.5 338 160.5 395

    $null = Add-RoundedBox $slide 365 190 185 72 '星间相对几何计算' '#eaf7ef' 17
    $null = Add-RoundedBox $slide 365 340 185 76 "遮挡、作用距离`n视场与姿态判断" '#eaf7ef' 16.5
    $null = Add-Arrow $slide 457.5 262 457.5 340

    $null = Add-RoundedBox $slide 642 125 270 58 '雷达、红外和光学原始观测生成' '#f4eefb' 16
    $null = Add-RoundedBox $slide 642 220 270 58 '目标检测与量测提取' '#f4eefb' 17
    $null = Add-RoundedBox $slide 642 315 270 58 '时间对齐、空间转换与质量检查' '#f4eefb' 16
    $null = Add-RoundedBox $slide 642 410 270 58 '标准观测形成' '#f4eefb' 17
    $null = Add-Arrow $slide 777 183 777 220
    $null = Add-Arrow $slide 777 278 777 315
    $null = Add-Arrow $slide 777 373 777 410
    $null = Add-Arrow $slide 303 283 335 283
    $null = Add-Arrow $slide 580 283 612 283

    # Slide 2: raw observation simulation and measurement formation.
    $slide = $presentation.Slides.Add(2, 12)
    $null = Add-TextBox $slide 110 8 740 45 '多模态原始观测仿真与滤波量测形成过程' 25 $true

    $topXs = @(18, 252, 486, 720)
    Add-ProcessCard $slide $topXs[0] 70 215 185 '卫星物理模型构建' '部件几何' "材料、辐射`n与散射属性" '#f4f8fc' '#eaf2fb'
    Add-ProcessCard $slide $topXs[1] 70 215 185 '状态与相对几何解算' '轨道状态与姿态' '星间相对几何' '#f4f8fc' '#eaf2fb'
    Add-ProcessCard $slide $topXs[2] 70 215 185 '三模态传感器响应计算' '光学反射与红外辐射' '雷达散射' '#f4faf6' '#eaf7ef'
    Add-ProcessCard $slide $topXs[3] 70 215 185 '原始观测生成' '光学/红外焦平面图像' '雷达距离—多普勒数据' '#f4faf6' '#eaf7ef'
    for ($index = 0; $index -lt 3; $index++) {
        $null = Add-Arrow $slide ($topXs[$index] + 215) 162.5 $topXs[$index + 1] 162.5
    }

    $bottomXs = @(125, 372.5, 620)
    Add-ProcessCard $slide $bottomXs[0] 330 215 185 '背景与传感器误差叠加' '背景及随机噪声' "系统、标定`n与成像误差" '#fff9ee' '#fff3df'
    Add-ProcessCard $slide $bottomXs[1] 330 215 185 '目标检测与精确定位' '响应区域检测' "亚像素/亚单元`n精确定位" '#fff9ee' '#fff3df'
    Add-ProcessCard $slide $bottomXs[2] 330 215 185 '标准观测形成' '量测值与协方差' "质量、时效`n及有效性信息" '#faf6fd' '#f4eefb'
    $null = Add-Arrow $slide ($bottomXs[0] + 215) 422.5 $bottomXs[1] 422.5
    $null = Add-Arrow $slide ($bottomXs[1] + 215) 422.5 $bottomXs[2] 422.5

    $turnX = $topXs[3] + 107.5
    $entryX = $bottomXs[0] + 107.5
    $null = Add-PlainLine $slide $turnX 255 $turnX 292
    $null = Add-PlainLine $slide $turnX 292 $entryX 292
    $null = Add-Arrow $slide $entryX 292 $entryX 330

    $presentation.SaveAs($output, 24)
}
finally {
    if ($null -ne $presentation) {
        $presentation.Close()
    }
    if ($null -ne $powerPoint) {
        $powerPoint.Quit()
    }
    if ($null -ne $presentation) {
        [Runtime.InteropServices.Marshal]::FinalReleaseComObject($presentation) | Out-Null
    }
    if ($null -ne $powerPoint) {
        [Runtime.InteropServices.Marshal]::FinalReleaseComObject($powerPoint) | Out-Null
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}

Write-Output $output
