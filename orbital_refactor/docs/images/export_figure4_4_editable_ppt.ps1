$ErrorActionPreference = 'Stop'

$imageDirectory = Join-Path (Get-Location).Path 'docs\images'
$outputPath = Join-Path $imageDirectory '图4-4_单星多模态滤波与融合结构_可编辑_类脑补充版.pptx'

function Convert-HexToOfficeRgb([string]$hex) {
    $value=$hex.TrimStart('#'); $r=[Convert]::ToInt32($value.Substring(0,2),16); $g=[Convert]::ToInt32($value.Substring(2,2),16); $b=[Convert]::ToInt32($value.Substring(4,2),16)
    return $r+256*$g+65536*$b
}

function Add-Box {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[string]$Fill,[string]$Line,[double]$FontSize=12,[bool]$Bold=$true)
    $shape=$Slide.Shapes.AddShape(5,$X,$Y,$W,$H); $shape.Name=$Name
    $shape.Fill.ForeColor.RGB=Convert-HexToOfficeRgb $Fill; $shape.Fill.Solid(); $shape.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Line; $shape.Line.Weight=1.5
    $shape.TextFrame.MarginLeft=4; $shape.TextFrame.MarginRight=4; $shape.TextFrame.MarginTop=2; $shape.TextFrame.MarginBottom=2; $shape.TextFrame.VerticalAnchor=3
    $shape.TextFrame.TextRange.Text=$Text; $shape.TextFrame.TextRange.ParagraphFormat.Alignment=2; $shape.TextFrame.TextRange.Font.Name='Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size=$FontSize; $shape.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}; $shape.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb '#172033'
    return $shape
}

function Add-Text {
    param($Slide,[string]$Name,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Text,[double]$FontSize=11,[string]$Color='#172033',[bool]$Bold=$true)
    $shape=$Slide.Shapes.AddTextbox(1,$X,$Y,$W,$H); $shape.Name=$Name; $shape.TextFrame.VerticalAnchor=3
    $shape.TextFrame.MarginLeft=0; $shape.TextFrame.MarginRight=0; $shape.TextFrame.MarginTop=0; $shape.TextFrame.MarginBottom=0
    $shape.TextFrame.TextRange.Text=$Text; $shape.TextFrame.TextRange.ParagraphFormat.Alignment=2; $shape.TextFrame.TextRange.Font.Name='Microsoft YaHei'
    $shape.TextFrame.TextRange.Font.Size=$FontSize; $shape.TextFrame.TextRange.Font.Bold=if($Bold){-1}else{0}; $shape.TextFrame.TextRange.Font.Color.RGB=Convert-HexToOfficeRgb $Color
    return $shape
}

function Add-Arrow {
    param($Slide,[string]$Name,[double]$X1,[double]$Y1,[double]$X2,[double]$Y2,[string]$Color='#334155',[bool]$Dashed=$false,[int]$ConnectorType=1,[bool]$Arrowhead=$true)
    $line=$Slide.Shapes.AddConnector($ConnectorType,$X1,$Y1,$X2,$Y2); $line.Name=$Name; $line.Line.ForeColor.RGB=Convert-HexToOfficeRgb $Color; $line.Line.Weight=1.5
    if($Dashed){$line.Line.DashStyle=4}; if($Arrowhead){$line.Line.EndArrowheadStyle=3}; return $line
}

$powerPoint=$null; $presentation=$null
try {
    $powerPoint=New-Object -ComObject PowerPoint.Application; $powerPoint.Visible=-1
    $presentation=$powerPoint.Presentations.Add(); $presentation.PageSetup.SlideWidth=960; $presentation.PageSetup.SlideHeight=548
    $slide=$presentation.Slides.Add(1,12)

    # Shared input layer.
    Add-Box $slide '共同输入容器' 20 18 655 82 '' '#F8FAFC' '#94A3B8' 12 $true | Out-Null
    Add-Text $slide '共同输入标题' 38 22 80 18 '共同输入' 11 '#475569' $true | Out-Null
    Add-Box $slide '共同预测状态' 42 45 140 42 '共同预测状态  x_pred，P_pred' '#EAF3FF' '#3979BD' 10.6 $true | Out-Null
    Add-Box $slide '雷达量测' 198 45 140 42 "雷达  rho，rho_dot`nR_rad，q_rad，有效标志" '#EAF8F0' '#3A8F66' 9.5 $true | Out-Null
    Add-Box $slide '红外量测' 354 45 140 42 "红外  Az，El`nR_ir，q_ir，有效标志" '#EAF8F0' '#3A8F66' 9.5 $true | Out-Null
    Add-Box $slide '光学量测' 510 45 140 42 "光学  u，v`nR_opt，q_opt，有效标志" '#EAF8F0' '#3A8F66' 9.5 $true | Out-Null
    Add-Box $slide '类脑辅助特征' 685 25 130 62 "类脑辅助特征`n稳定度·连续性·锚定年龄" '#F4ECFF' '#8557B5' 9.6 $true | Out-Null
    Add-Box $slide '融合模式配置' 830 25 100 62 "融合模式配置`n结构择一运行" '#F1F5F9' '#64748B' 10.2 $true | Out-Null

    # Alternative mode panels.
    Add-Box $slide '统一滤波面板' 20 120 430 305 '' '#FBFDFF' '#7AA6D3' 12 $true | Out-Null
    Add-Box $slide '联邦滤波面板' 470 120 470 305 '' '#FFFDF8' '#D8A15A' 12 $true | Out-Null
    Add-Text $slide '统一滤波标题' 115 132 240 28 'A  统一滤波模式' 17 '#285F99' $true | Out-Null
    Add-Text $slide '联邦滤波标题' 575 132 260 28 'B  分模态联邦滤波模式' 17 '#9A5C12' $true | Out-Null

    Add-Box $slide '统一滤波输入' 80 174 310 40 '共同预测 + 经观测/类脑辅助质量评价的有效量测' '#F1F5F9' '#94A3B8' 9.6 $true | Out-Null
    Add-Box $slide '顺序更新' 48 238 175 70 "顺序更新`n按确定次序依次执行EKF" '#EAF3FF' '#3979BD' 12 $true | Out-Null
    Add-Box $slide '联合更新' 247 238 175 70 "联合更新`n分块堆叠 z、H、R" '#EAF3FF' '#3979BD' 12 $true | Out-Null
    Add-Text $slide '统一滤波约束' 86 313 300 22 '更新方式二选一；每条物理观测仅使用一次' 9.7 '#526174' $true | Out-Null
    Add-Box $slide '统一滤波后验' 130 346 210 52 '统一滤波后验  x_u，P_u' '#EAF3FF' '#3979BD' 13 $true | Out-Null

    Add-Box $slide '联邦滤波输入' 540 174 330 40 '共同预测 + 经观测/类脑辅助质量评价的分模态输入' '#F1F5F9' '#94A3B8' 9.6 $true | Out-Null
    Add-Box $slide '雷达局部滤波' 490 232 135 58 "雷达局部滤波`nx_rad，P_rad，NIS" '#EAF8F0' '#3A8F66' 10.2 $true | Out-Null
    Add-Box $slide '红外局部滤波' 638 232 135 58 "红外局部滤波`nx_ir，P_ir，NIS" '#EAF8F0' '#3A8F66' 10.2 $true | Out-Null
    Add-Box $slide '光学局部滤波' 786 232 135 58 "光学局部滤波`nx_opt，P_opt，NIS" '#EAF8F0' '#3A8F66' 10.2 $true | Out-Null
    Add-Box $slide '分支相关性条件' 625 308 175 40 '分支相关性条件' '#F1F5F9' '#64748B' 11 $true | Out-Null
    Add-Box $slide '信息融合' 500 362 190 48 "信息融合`n独立性已由信息分配保证" '#FFF4DF' '#C47A19' 9.8 $true | Out-Null
    Add-Box $slide 'CI一致性融合' 720 362 190 48 "CI一致性融合`n局部估计交叉相关未知" '#FFF4DF' '#C47A19' 9.8 $true | Out-Null

    # Mode selection and shared inputs.
    Add-Arrow $slide '共同输入到统一滤波' 350 100 235 174 '#64748B' | Out-Null
    Add-Arrow $slide '共同输入到联邦滤波' 505 100 705 174 '#64748B' | Out-Null
    Add-Arrow $slide '类脑特征辅助统一质量评价' 710 87 330 174 '#8557B5' $true 3 $true | Out-Null
    Add-Arrow $slide '类脑特征辅助分模态质量评价' 775 87 780 174 '#8557B5' $true 3 $true | Out-Null
    Add-Arrow $slide '选择统一滤波模式' 850 87 330 120 '#64748B' $true 3 $true | Out-Null
    Add-Arrow $slide '选择联邦滤波模式' 905 87 780 120 '#64748B' $true 3 $true | Out-Null

    # Unified-filtering path.
    Add-Arrow $slide '统一输入到顺序更新' 175 214 135 238 '#3979BD' | Out-Null
    Add-Arrow $slide '统一输入到联合更新' 295 214 334 238 '#3979BD' | Out-Null
    Add-Arrow $slide '顺序更新到统一后验' 135 308 185 346 '#3979BD' | Out-Null
    Add-Arrow $slide '联合更新到统一后验' 334 308 285 346 '#3979BD' | Out-Null

    # Federated-filtering path.
    Add-Arrow $slide '联邦输入到雷达分支' 590 214 557 232 '#3A8F66' | Out-Null
    Add-Arrow $slide '联邦输入到红外分支' 705 214 705 232 '#3A8F66' | Out-Null
    Add-Arrow $slide '联邦输入到光学分支' 820 214 853 232 '#3A8F66' | Out-Null
    Add-Arrow $slide '雷达分支到相关性' 557 290 660 308 '#64748B' | Out-Null
    Add-Arrow $slide '红外分支到相关性' 705 290 705 308 '#64748B' | Out-Null
    Add-Arrow $slide '光学分支到相关性' 853 290 765 308 '#64748B' | Out-Null
    Add-Arrow $slide '独立分支信息融合' 670 348 595 362 '#C47A19' | Out-Null
    Add-Arrow $slide '未知相关采用CI' 755 348 815 362 '#C47A19' | Out-Null

    # Common output and CANN feedback.
    Add-Box $slide '统一状态输出' 270 445 280 50 "统一状态输出  x_f，P_f`n由后验动力学计算派生加速度" '#EAF3FF' '#3979BD' 11.4 $true | Out-Null
    Add-Box $slide '可信后验软锚定' 600 445 225 50 "可信后验软锚定`n更新下一周期类脑导航状态" '#F4ECFF' '#8557B5' 10.7 $true | Out-Null
    Add-Arrow $slide '统一后验到状态输出' 235 398 360 445 '#3979BD' | Out-Null
    Add-Arrow $slide '信息融合到状态输出' 595 410 445 445 '#C47A19' | Out-Null
    Add-Arrow $slide 'CI融合到状态输出' 815 410 500 445 '#C47A19' | Out-Null
    Add-Arrow $slide '状态输出到软锚定' 550 470 600 470 '#8557B5' | Out-Null
    Add-Box $slide '融合结构边界说明' 70 510 820 25 '类脑特征仅辅助质量评价，不作为独立物理量测；两种结构择一运行，CI仅融合对同一目标形成的局部后验' '#F8FAFC' '#CBD5E1' 9.2 $true | Out-Null

    $presentation.SaveAs($outputPath,24)
}
finally {
    if($presentation-ne$null){$presentation.Close()}; if($powerPoint-ne$null){$powerPoint.Quit()}
    if($presentation-ne$null){[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)}
    if($powerPoint-ne$null){[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)}
    [GC]::Collect(); [GC]::WaitForPendingFinalizers()
}

Get-Item -LiteralPath $outputPath | Select-Object FullName,Length,LastWriteTime
