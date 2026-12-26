$ErrorActionPreference = 'Stop'

$imageDirectory = Join-Path (Get-Location).Path 'docs\images'
$outputPath = Join-Path $imageDirectory '图4-3_类脑导航状态表征与双状态交互原理_可编辑.pptx'

function Convert-HexToOfficeRgb([string]$hex) {
    $value = $hex.TrimStart('#')
    $r = [Convert]::ToInt32($value.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($value.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($value.Substring(4, 2), 16)
    return $r + 256 * $g + 65536 * $b
}

function Blend-Hex([string]$start, [string]$finish, [double]$t) {
    $t = [Math]::Max(0.0, [Math]::Min(1.0, $t))
    $a = $start.TrimStart('#'); $b = $finish.TrimStart('#')
    $ar = [Convert]::ToInt32($a.Substring(0,2),16); $ag = [Convert]::ToInt32($a.Substring(2,2),16); $ab = [Convert]::ToInt32($a.Substring(4,2),16)
    $br = [Convert]::ToInt32($b.Substring(0,2),16); $bg = [Convert]::ToInt32($b.Substring(2,2),16); $bb = [Convert]::ToInt32($b.Substring(4,2),16)
    $r = [int]($ar + ($br - $ar) * $t); $g = [int]($ag + ($bg - $ag) * $t); $blue = [int]($ab + ($bb - $ab) * $t)
    return $r + 256 * $g + 65536 * $blue
}

function Activity-Rgb([double]$value) {
    if ($value -lt 0.5) { return Blend-Hex '#240046' '#8B0AA5' ($value * 2.0) }
    return Blend-Hex '#8B0AA5' '#FACC15' (($value - 0.5) * 2.0)
}

function Add-Box {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[string]$Fill,[string]$Line,[double]$FontSize=13,[bool]$Bold=$true)
    $shape=$Slide.Shapes.AddShape(5,$X,$Y,$W,$H); $shape.Name=$Name
    $shape.Fill.ForeColor.RGB=Convert-HexToOfficeRgb $Fill; $shape.Fill.Solid()
    $shape.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Line; $shape.Line.Weight=1.5
    $shape.TextFrame.MarginLeft=4; $shape.TextFrame.MarginRight=4; $shape.TextFrame.MarginTop=2; $shape.TextFrame.MarginBottom=2
    $shape.TextFrame.VerticalAnchor=3; $shape.TextFrame.TextRange.Text=$Text
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment=2; $shape.TextFrame.TextRange.Font.Name='Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size=$FontSize; $shape.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}
    $shape.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb '#172033'
    return $shape
}

function Add-Text {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[double]$FontSize=11,[string]$Color='#172033',[bool]$Bold=$true)
    $shape=$Slide.Shapes.AddTextbox(1,$X,$Y,$W,$H); $shape.Name=$Name
    $shape.TextFrame.MarginLeft=0; $shape.TextFrame.MarginRight=0; $shape.TextFrame.MarginTop=0; $shape.TextFrame.MarginBottom=0
    $shape.TextFrame.VerticalAnchor=3; $shape.TextFrame.TextRange.Text=$Text
    $shape.TextFrame.TextRange.ParagraphFormat.Alignment=2; $shape.TextFrame.TextRange.Font.Name='Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size=$FontSize; $shape.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}
    $shape.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb $Color
    return $shape
}

function Add-Arrow {
    param($Slide,[string]$Name,[double]$X1,[double]$Y1,[double]$X2,[double]$Y2,[string]$Color='#334155',[bool]$Dashed=$false,[int]$ConnectorType=1,[bool]$Arrowhead=$true)
    $line=$Slide.Shapes.AddConnector($ConnectorType,$X1,$Y1,$X2,$Y2); $line.Name=$Name
    $line.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Color; $line.Line.Weight=1.5
    if($Dashed){$line.Line.DashStyle=4}; if($Arrowhead){$line.Line.EndArrowheadStyle=3}
    $line.ZOrder(1); return $line
}

function Add-ActivityCell {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[double]$Value,[int]$ShapeType=5)
    $shape=$Slide.Shapes.AddShape($ShapeType,$X,$Y,$W,$H); $shape.Name=$Name
    $shape.Fill.ForeColor.RGB=Activity-Rgb $Value; $shape.Fill.Solid()
    $shape.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#FFFFFF'; $shape.Line.Weight=0.55
    return $shape
}

$powerPoint=$null; $presentation=$null
try {
    $powerPoint=New-Object -ComObject PowerPoint.Application; $powerPoint.Visible=-1
    $presentation=$powerPoint.Presentations.Add(); $presentation.PageSetup.SlideWidth=960; $presentation.PageSetup.SlideHeight=558
    $slide=$presentation.Slides.Add(1,12)

    # Overall CANN-state container and three editable mechanism panels.
    Add-Box $slide '类脑导航状态容器' 20 12 920 305 '' '#FBF9FF' '#9B7BBD' 13 $true | Out-Null
    Add-Text $slide '类脑导航状态标题' 365 22 230 28 '类脑导航状态' 18 '#5F3F83' $true | Out-Null
    Add-Box $slide 'RingCANN面板' 42 64 270 230 '' '#FFFFFF' '#D8CCE6' 13 $true | Out-Null
    Add-Box $slide 'RTN活动面板' 345 64 270 230 '' '#FFFFFF' '#D8CCE6' 13 $true | Out-Null
    Add-Box $slide '位置活动面板' 648 64 270 230 '' '#FFFFFF' '#D8CCE6' 13 $true | Out-Null
    Add-Text $slide 'RingCANN标题' 58 73 238 24 '方向 / 相位表征（Ring CANN）' 13 '#172033' $true | Out-Null
    Add-Text $slide 'RTN标题' 365 73 230 24 '局部空间表征（RTN平面）' 13 '#172033' $true | Out-Null
    Add-Text $slide '位置活动标题' 668 73 230 24 '位置活动与质量特征' 13 '#172033' $true | Out-Null

    # Ring CANN: editable neuron circles with an activity bump.
    $cx=177.0; $cy=187.0; $radius=66.0; $peak=42.0; $nodeCount=28
    $ring=$slide.Shapes.AddShape(9,$cx-$radius,$cy-$radius,2*$radius,2*$radius); $ring.Name='环形拓扑'
    $ring.Fill.Visible=0; $ring.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#C4B5D9'; $ring.Line.Weight=1.2
    for($i=0;$i -lt $nodeCount;$i++){
        $angle=360.0*$i/$nodeCount; $rad=$angle*[Math]::PI/180.0
        $delta=(($angle-$peak+540.0)%360.0)-180.0; $activity=[Math]::Exp(-0.5*[Math]::Pow($delta/30.0,2))
        $size=7.0+5.0*$activity; $x=$cx+$radius*[Math]::Cos($rad)-$size/2; $y=$cy-$radius*[Math]::Sin($rad)-$size/2
        Add-ActivityCell $slide ("方向神经元_{0:D2}" -f $i) $x $y $size $size $activity 9 | Out-Null
    }
    Add-Arrow $slide '相位解码指针' $cx $cy ($cx+48) ($cy-48) '#8557B5' $false 1 $false | Out-Null
    Add-Arrow $slide '活动峰迁移' 140 124 217 125 '#8557B5' $false 3 $true | Out-Null
    Add-Text $slide '相位解码标签' 137 186 80 20 '相位解码' 10.5 '#475569' $true | Out-Null
    Add-Text $slide '活动峰标签' 216 143 58 18 '活动峰' 10 '#8557B5' $true | Out-Null
    Add-Text $slide '相位增量标签' 218 112 36 18 'Δφ' 11 '#8557B5' $true | Out-Null

    # RTN activity field: 9x9 editable cells with a Gaussian activity peak.
    $gx=390.0; $gy=112.0; $cell=16.0; $gridCount=9
    for($row=0;$row -lt $gridCount;$row++){
        for($col=0;$col -lt $gridCount;$col++){
            $nx=($col-5.2)/2.1; $ny=($row-4.1)/2.4; $value=[Math]::Exp(-0.5*($nx*$nx+$ny*$ny))
            Add-ActivityCell $slide ("RTN活动_{0}_{1}" -f $row,$col) ($gx+$col*$cell) ($gy+$row*$cell) $cell $cell $value 1 | Out-Null
        }
    }
    Add-Text $slide '径向轴' 363 157 24 74 '径向 R' 10.5 '#475569' $true | Out-Null
    $slide.Shapes.Item('径向轴').Rotation=270
    Add-Text $slide '沿轨轴' 420 258 86 20 '沿轨 T' 10.5 '#475569' $true | Out-Null
    Add-Arrow $slide 'RTN位移向量' 420 232 478 193 '#22AFC9' $false 1 $true | Out-Null
    Add-Text $slide 'RTN位移标签' 391 224 86 18 'ΔrR，ΔrT' 10 '#22AFC9' $true | Out-Null
    Add-Text $slide 'RTN峰值标记' 474 181 20 22 '×' 18 '#22AFC9' $true | Out-Null

    # Place activity and compact quality features.
    $px=707.0; $py=106.0; $pcell=27.0; $gap=5.0
    $place=@(
        @(0.05,0.08,0.12,0.08,0.04),
        @(0.08,0.18,0.42,0.24,0.08),
        @(0.12,0.45,1.00,0.58,0.16),
        @(0.07,0.22,0.52,0.30,0.10),
        @(0.03,0.07,0.14,0.09,0.04)
    )
    for($row=0;$row -lt 5;$row++){
        for($col=0;$col -lt 5;$col++){
            Add-ActivityCell $slide ("位置活动_{0}_{1}" -f $row,$col) ($px+$col*($pcell+$gap)) ($py+$row*($pcell+$gap)) $pcell $pcell $place[$row][$col] 5 | Out-Null
        }
    }
    Add-Text $slide '联合编码标签' 685 267 205 18 '方向 + 局部位置联合编码' 10.5 '#475569' $true | Out-Null
    Add-Box $slide '活动稳定度' 665 286 78 24 '活动稳定度' '#F8FAFC' '#CBD5E1' 8.7 $true | Out-Null
    Add-Box $slide '锚定年龄' 750 286 70 24 '锚定年龄' '#F8FAFC' '#CBD5E1' 8.7 $true | Out-Null
    Add-Box $slide '预测锚定残差' 827 286 91 24 '预测—锚定残差' '#F8FAFC' '#CBD5E1' 8.2 $true | Out-Null

    # Bottom dual-state interaction loop.
    $prob=Add-Box $slide '概率状态与动力学预测' 25 407 190 62 "概率状态与动力学预测`n位置、速度及协方差" '#EAF3FF' '#3979BD' 12.5 $true
    $quality=Add-Box $slide '多模态观测质量评价' 260 407 200 62 "多模态观测质量评价`n统计一致性 + 类脑连续性" '#FFF4DF' '#C47A19' 12.0 $true
    $filter=Add-Box $slide '概率滤波与多模态融合' 500 407 190 62 '概率滤波与多模态融合' '#FFF4DF' '#C47A19' 12.5 $true
    $posterior=Add-Box $slide '可信概率后验' 730 407 205 62 "可信概率后验`n更新状态与协方差" '#EAF3FF' '#3979BD' 12.3 $true
    $obs=Add-Box $slide '三模态物理量测' 215 332 150 38 '雷达 / 红外 / 光学量测' '#EAF8F0' '#3A8F66' 10.5 $true

    Add-Arrow $slide '概率统计一致性' 215 438 260 438 '#3979BD' | Out-Null
    Add-Text $slide '残差NIS标签' 207 414 64 18 '残差 / NIS' 9.5 '#3979BD' $true | Out-Null
    Add-Arrow $slide '物理量测进入评价' 290 370 335 407 '#3A8F66' | Out-Null
    Add-Arrow $slide '质量评价到融合' 460 438 500 438 '#C47A19' | Out-Null
    Add-Text $slide '有效降权标签' 451 414 65 18 '有效 / 降权' 9.2 '#A56512' $true | Out-Null
    Add-Arrow $slide '融合形成后验' 690 438 730 438 '#3979BD' | Out-Null

    Add-Arrow $slide '运动增量驱动CANN' 120 407 155 317 '#8557B5' | Out-Null
    Add-Text $slide '运动增量标签' 68 345 110 32 "运动增量`nΔφ，ΔrR，ΔrT" 9.6 '#8557B5' $true | Out-Null
    Add-Arrow $slide '类脑连续性辅助评价' 420 317 420 407 '#8557B5' $true | Out-Null
    Add-Text $slide '连续性辅助标签' 416 345 104 18 '解码连续性辅助' 9.5 '#8557B5' $true | Out-Null
    Add-Arrow $slide '可信后验软锚定' 832 407 815 317 '#8557B5' | Out-Null
    Add-Text $slide '软锚定标签' 800 345 118 18 '可信后验软锚定' 9.6 '#8557B5' $true | Out-Null

    Add-Arrow $slide '后验进入下一周期' 832 469 120 469 '#3979BD' $true 3 $true | Out-Null
    Add-Text $slide '下一周期标签' 405 475 150 18 '进入下一估计周期' 10 '#3979BD' $true | Out-Null
    Add-Box $slide '类脑使用边界说明' 185 515 590 32 '类脑解码仅用于连续性与质量辅助，不作为独立物理量测进入概率滤波' '#F8FAFC' '#CBD5E1' 10.2 $true | Out-Null

    $presentation.SaveAs($outputPath,24)
}
finally {
    if($presentation-ne$null){$presentation.Close()}; if($powerPoint-ne$null){$powerPoint.Quit()}
    if($presentation-ne$null){[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)}
    if($powerPoint-ne$null){[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)}
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}

Get-Item -LiteralPath $outputPath | Select-Object FullName,Length,LastWriteTime
