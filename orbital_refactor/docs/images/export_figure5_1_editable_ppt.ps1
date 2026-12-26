$ErrorActionPreference = 'Stop'

$imageDirectory = Join-Path (Get-Location).Path 'docs\images'
$outputPath = Join-Path $imageDirectory '图5-1_多星协同观测与节点信息交互示意图_可编辑.pptx'

function Convert-HexToOfficeRgb([string]$hex) {
    $v=$hex.TrimStart('#'); $r=[Convert]::ToInt32($v.Substring(0,2),16); $g=[Convert]::ToInt32($v.Substring(2,2),16); $b=[Convert]::ToInt32($v.Substring(4,2),16)
    return $r+256*$g+65536*$b
}
function Add-Box {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[string]$Fill,[string]$Line,[double]$FontSize=11,[bool]$Bold=$true)
    $s=$Slide.Shapes.AddShape(5,$X,$Y,$W,$H); $s.Name=$Name; $s.Fill.ForeColor.RGB=Convert-HexToOfficeRgb $Fill; $s.Fill.Solid(); $s.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Line; $s.Line.Weight=1.5
    $s.TextFrame.MarginLeft=4; $s.TextFrame.MarginRight=4; $s.TextFrame.MarginTop=2; $s.TextFrame.MarginBottom=2; $s.TextFrame.VerticalAnchor=3
    $s.TextFrame.TextRange.Text=$Text; $s.TextFrame.TextRange.ParagraphFormat.Alignment=2; $s.TextFrame.TextRange.Font.Name='Microsoft YaHei'; $s.TextFrame.TextRange.Font.Size=$FontSize; $s.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}; $s.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb '#172033'
    return $s
}
function Add-Text {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[double]$FontSize=10,[string]$Color='#172033',[bool]$Bold=$true)
    $s=$Slide.Shapes.AddTextbox(1,$X,$Y,$W,$H); $s.Name=$Name; $s.TextFrame.VerticalAnchor=3; $s.TextFrame.MarginLeft=0; $s.TextFrame.MarginRight=0; $s.TextFrame.MarginTop=0; $s.TextFrame.MarginBottom=0
    $s.TextFrame.TextRange.Text=$Text; $s.TextFrame.TextRange.ParagraphFormat.Alignment=2; $s.TextFrame.TextRange.Font.Name='Microsoft YaHei'; $s.TextFrame.TextRange.Font.Size=$FontSize; $s.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}; $s.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb $Color
    return $s
}
function Add-Line {
    param($Slide,[string]$Name,[double]$X1,[double]$Y1,[double]$X2,[double]$Y2,[string]$Color,[bool]$Dashed=$false,[bool]$BeginArrow=$false,[bool]$EndArrow=$true,[double]$Weight=1.8)
    $s=$Slide.Shapes.AddConnector(1,$X1,$Y1,$X2,$Y2); $s.Name=$Name; $s.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Color; $s.Line.Weight=$Weight
    if($Dashed){$s.Line.DashStyle=4}; if($BeginArrow){$s.Line.BeginArrowheadStyle=3}; if($EndArrow){$s.Line.EndArrowheadStyle=3}; return $s
}
function Add-Satellite {
    param($Slide,[string]$Name,[double]$X,[double]$Y)
    $p1=$Slide.Shapes.AddShape(1,$X-53,$Y-12,35,24); $p1.Name="$Name 左太阳翼"; $p1.Fill.ForeColor.RGB=Convert-HexToOfficeRgb '#DCEcff'; $p1.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#3979BD'
    $p2=$Slide.Shapes.AddShape(1,$X+18,$Y-12,35,24); $p2.Name="$Name 右太阳翼"; $p2.Fill.ForeColor.RGB=Convert-HexToOfficeRgb '#DCEcff'; $p2.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#3979BD'
    Add-Box $Slide "$Name 星体" ($X-19) ($Y-22) 38 44 $Name '#F8FAFC' '#334155' 11.5 $true | Out-Null
    Add-Text $Slide "$Name 三模态能力" ($X-65) ($Y+28) 130 30 "雷达 · 红外 · 光学`n本地目标估计" 8.2 '#526174' $true | Out-Null
}

$powerPoint=$null; $presentation=$null
try {
    $powerPoint=New-Object -ComObject PowerPoint.Application; $powerPoint.Visible=-1
    $presentation=$powerPoint.Presentations.Add(); $presentation.PageSetup.SlideWidth=960; $presentation.PageSetup.SlideHeight=540
    $slide=$presentation.Slides.Add(1,12)

    Add-Text $slide '示意说明' 690 12 235 20 '设计示意，空间关系非按比例' 9 '#64748B' $true | Out-Null

    # Four tri-modal sensing satellites and two targets.
    Add-Satellite $slide 'S1' 120 120
    Add-Satellite $slide 'S2' 340 82
    Add-Satellite $slide 'S3' 555 125
    Add-Satellite $slide 'S4' 260 335
    $target1=$slide.Shapes.AddShape(9,780,145,50,50); $target1.Name='目标T1'; $target1.Fill.ForeColor.RGB=Convert-HexToOfficeRgb '#FFF1DF'; $target1.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#C47A19'; $target1.Line.Weight=1.8
    Add-Text $slide '目标T1标签' 755 198 100 20 '目标 T1' 9.5 '#8A510F' $true | Out-Null
    $target2=$slide.Shapes.AddShape(9,660,330,50,50); $target2.Name='目标T2'; $target2.Fill.ForeColor.RGB=Convert-HexToOfficeRgb '#FFF1DF'; $target2.Line.ForeColor.RGB=Convert-HexToOfficeRgb '#C47A19'; $target2.Line.Weight=1.8
    Add-Text $slide '目标T2标签' 635 383 100 20 '目标 T2' 9.5 '#8A510F' $true | Out-Null

    # Multiple satellites observe the same targets.
    Add-Line $slide 'S1观测T1' 160 120 780 165 '#D97706' $false $false $true 2.0 | Out-Null
    Add-Line $slide 'S2观测T1' 380 92 780 165 '#D97706' $false $false $true 2.0 | Out-Null
    Add-Line $slide 'S3观测T1' 595 135 780 165 '#D97706' $false $false $true 2.0 | Out-Null
    Add-Text $slide '共同观测T1标签' 645 95 135 18 '多星共同观测 T1' 9.5 '#9A5C12' $true | Out-Null
    Add-Line $slide 'S2观测T2' 355 110 660 350 '#D97706' $false $false $true 2.0 | Out-Null
    Add-Line $slide 'S4观测T2' 300 335 660 350 '#D97706' $false $false $true 2.0 | Out-Null
    Add-Text $slide '共同观测T2标签' 470 315 135 18 '多星共同观测 T2' 9.5 '#9A5C12' $true | Out-Null

    # Communication topology among observing nodes.
    Add-Line $slide 'S1与S2通信' 160 108 300 88 '#2563A8' $true $true $true 2.0 | Out-Null
    Add-Line $slide 'S2与S3通信' 380 92 515 118 '#2563A8' $true $true $true 2.0 | Out-Null
    Add-Line $slide 'S1与S4通信' 140 145 240 310 '#2563A8' $true $true $true 2.0 | Out-Null
    Add-Line $slide 'S4与S3通信' 300 325 525 150 '#2563A8' $true $true $true 2.0 | Out-Null
    Add-Text $slide '协同消息标签' 330 220 175 18 '交换同目标局部估计' 9.5 '#1F568A' $true | Out-Null

    Add-Box $slide '节点协同消息' 32 438 330 65 "各观测节点形成目标局部估计`n目标/航迹标识 · x，P · 来源与谱系 · 时间戳 · 质量与健康状态" '#F1F5F9' '#64748B' 9.0 $true | Out-Null
    Add-Box $slide '同目标协同说明' 382 438 300 65 "同一目标的多份局部估计进入协同层`n完成时间对齐、来源校验和相关性一致处理" '#F8FAFC' '#94A3B8' 9.2 $true | Out-Null
    Add-Line $slide '观测边图例' 708 458 768 458 '#D97706' $false $false $true 2.2 | Out-Null
    Add-Text $slide '观测边图例文字' 778 448 175 20 '三模态目标观测边（有方向）' 8.8 '#7C4A0C' $true | Out-Null
    Add-Line $slide '通信边图例' 708 486 768 486 '#2563A8' $true $true $true 2.0 | Out-Null
    Add-Text $slide '通信边图例文字' 778 476 175 20 '状态报告通信边（双向示意）' 8.8 '#1F568A' $true | Out-Null

    $presentation.SaveAs($outputPath,24)
}
finally {
    if($presentation-ne$null){$presentation.Close()}; if($powerPoint-ne$null){$powerPoint.Quit()}
    if($presentation-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)}
    if($powerPoint-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)}
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}
Get-Item -LiteralPath $outputPath | Select-Object FullName,Length,LastWriteTime
