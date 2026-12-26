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
    param($Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
          [string]$Text, [float]$FontSize = 16, [string]$Color = '#172033')
    $shape = $Slide.Shapes.AddTextbox(1, $Left, $Top, $Width, $Height)
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = -1
    $shape.TextFrame.TextRange.Font.Color.RGB = Get-RgbValue $Color
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.WordWrap = -1
    $shape.TextFrame.MarginLeft = 2
    $shape.TextFrame.MarginRight = 2
    return $shape
}

function Add-Panel {
    param($Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
          [string]$Title)
    $shape = $Slide.Shapes.AddShape(5, $Left, $Top, $Width, $Height)
    $shape.Fill.ForeColor.RGB = Get-RgbValue '#fbfdff'
    $shape.Line.ForeColor.RGB = Get-RgbValue '#94a3b8'
    $shape.Line.Weight = 1.4
    $null = Add-TextBox $Slide ($Left + 5) ($Top + 5) ($Width - 10) 30 $Title 15 '#1e3a5f'
    return $shape
}

function Add-RoundedBox {
    param($Slide, [float]$Left, [float]$Top, [float]$Width, [float]$Height,
          [string]$Text, [string]$FillColor = '#eef5fb', [float]$FontSize = 12)
    $shape = $Slide.Shapes.AddShape(5, $Left, $Top, $Width, $Height)
    $shape.Fill.ForeColor.RGB = Get-RgbValue $FillColor
    $shape.Line.ForeColor.RGB = Get-RgbValue '#94a3b8'
    $shape.Line.Weight = 1.2
    $shape.TextFrame.TextRange.Text = $Text
    $shape.TextFrame.TextRange.Font.Name = 'Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size = $FontSize
    $shape.TextFrame.TextRange.Font.Bold = -1
    $shape.TextFrame.TextRange.Font.Color.RGB = Get-RgbValue '#172033'
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
    $shape.TextFrame.VerticalAnchor = 3
    $shape.TextFrame.WordWrap = -1
    return $shape
}

function Add-Arrow {
    param($Slide, [float]$X1, [float]$Y1, [float]$X2, [float]$Y2,
          [string]$Color = '#334155', [float]$Weight = 1.7)
    $line = $Slide.Shapes.AddLine($X1, $Y1, $X2, $Y2)
    $line.Line.ForeColor.RGB = Get-RgbValue $Color
    $line.Line.Weight = $Weight
    $line.Line.EndArrowheadStyle = 3
    return $line
}

$outputDirectory = if ($env:FIGURE3_3_OUTPUT_DIR) {
    $env:FIGURE3_3_OUTPUT_DIR
} else {
    $PSScriptRoot
}
$output = Join-Path $outputDirectory '图3-3_卫星状态感知坐标系及星间观测几何关系_可编辑版.pptx'
$assetDirectory = Join-Path $outputDirectory '_figure3_3_assets'

$powerPoint = $null
$presentation = $null
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $presentation = $powerPoint.Presentations.Add()
    $presentation.PageSetup.SlideWidth = 960
    $presentation.PageSetup.SlideHeight = 540
    $slide = $presentation.Slides.Add(1, 12)

    $null = Add-TextBox $slide 90 5 780 45 '卫星状态感知坐标系及星间观测几何关系' 25
    $null = Add-Panel $slide 18 60 225 220 '（a） ECI惯性坐标系'
    $null = Add-Panel $slide 252 60 300 220 '（b） RTN局部轨道坐标系'
    $null = Add-Panel $slide 561 60 381 220 '（c） 本体与传感器坐标转换'
    $null = Add-Panel $slide 45 295 870 225 '（d） 雷达、红外和光学星间观测几何'

    $slide.Shapes.AddPicture((Join-Path $assetDirectory 'ECI.png'), 0, -1, 52, 100, 155, 145) | Out-Null
    $slide.Shapes.AddPicture((Join-Path $assetDirectory 'RTN.png'), 0, -1, 285, 95, 235, 155) | Out-Null
    $slide.Shapes.AddPicture((Join-Path $assetDirectory 'scenario.png'), 0, -1, 80, 345, 800, 155) | Out-Null

    # Editable coordinate transformation chain.
    $chainY = 101
    $chainXs = @(580, 656, 732, 824)
    $chainWs = @(58, 58, 74, 94)
    $chainTexts = @('ECI', 'RTN', '本体 b', '传感器 s')
    for ($i = 0; $i -lt 4; $i++) {
        $null = Add-RoundedBox $slide $chainXs[$i] $chainY $chainWs[$i] 38 $chainTexts[$i] '#eef5fb' 11
        if ($i -lt 3) {
            $null = Add-Arrow $slide ($chainXs[$i] + $chainWs[$i]) 120 $chainXs[$i + 1] 120
        }
    }

    # Editable simplified satellite body and body-frame axes.
    $body = $slide.Shapes.AddShape(1, 690, 170, 82, 45)
    $body.Fill.ForeColor.RGB = Get-RgbValue '#dbe6f1'
    $body.Line.ForeColor.RGB = Get-RgbValue '#334155'
    $leftArray = $slide.Shapes.AddShape(1, 630, 178, 52, 29)
    $leftArray.Fill.ForeColor.RGB = Get-RgbValue '#9fc3df'
    $leftArray.Line.ForeColor.RGB = Get-RgbValue '#334155'
    $rightArray = $slide.Shapes.AddShape(1, 780, 178, 48, 29)
    $rightArray.Fill.ForeColor.RGB = Get-RgbValue '#9fc3df'
    $rightArray.Line.ForeColor.RGB = Get-RgbValue '#334155'
    $null = Add-Arrow $slide 731 192 795 192 '#2563eb' 2
    $null = Add-Arrow $slide 731 192 731 152 '#16a34a' 2
    $null = Add-Arrow $slide 731 192 700 225 '#dc2626' 2
    $null = Add-TextBox $slide 770 177 35 20 'x_b' 10 '#2563eb'
    $null = Add-TextBox $slide 718 145 30 20 'z_b' 10 '#16a34a'
    $null = Add-TextBox $slide 690 211 35 20 'y_b' 10 '#dc2626'

    # +x_s is explicitly the sensor boresight; y_s-z_s span the image plane.
    $plane = $slide.Shapes.AddShape(1, 855, 158, 20, 70)
    $plane.Fill.ForeColor.RGB = Get-RgbValue '#dbeafe'
    $plane.Fill.Transparency = 0.25
    $plane.Line.ForeColor.RGB = Get-RgbValue '#0284c7'
    $null = Add-Arrow $slide 772 182 910 182 '#f59e0b' 2.4
    $null = Add-TextBox $slide 820 153 95 24 '+x_s（光轴）' 11 '#f59e0b'
    $null = Add-Arrow $slide 865 193 865 150 '#0284c7' 1.6
    $null = Add-Arrow $slide 865 193 835 220 '#0284c7' 1.6
    $null = Add-TextBox $slide 820 218 95 22 'y_s—z_s像面' 10 '#0284c7'
    $null = Add-TextBox $slide 610 238 285 30 '姿态矩阵与安装矩阵完成 ECI—本体—传感器坐标转换' 10 '#475569'

    $presentation.SaveAs($output, 24)
}
finally {
    if ($null -ne $presentation) { $presentation.Close() }
    if ($null -ne $powerPoint) { $powerPoint.Quit() }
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
