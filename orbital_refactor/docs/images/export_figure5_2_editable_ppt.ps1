$ErrorActionPreference='Stop'
$dir=Join-Path (Get-Location).Path 'docs\images'
$output=Join-Path $dir '图5-2_多星协同状态更新与相关性处理流程图_可编辑.pptx'

function Rgb([string]$hex){$v=$hex.TrimStart('#');$r=[Convert]::ToInt32($v.Substring(0,2),16);$g=[Convert]::ToInt32($v.Substring(2,2),16);$b=[Convert]::ToInt32($v.Substring(4,2),16);return $r+256*$g+65536*$b}
function Box($s,[string]$n,[double]$x,[double]$y,[double]$w,[double]$h,[string]$t,[string]$fill,[string]$line,[double]$fs=11,[int]$type=5){
    $a=$s.Shapes.AddShape($type,$x,$y,$w,$h);$a.Name=$n;$a.Fill.ForeColor.RGB=Rgb $fill;$a.Fill.Solid();$a.Line.ForeColor.RGB=Rgb $line;$a.Line.Weight=1.5
    $a.TextFrame.MarginLeft=4;$a.TextFrame.MarginRight=4;$a.TextFrame.MarginTop=2;$a.TextFrame.MarginBottom=2;$a.TextFrame.VerticalAnchor=3
    $a.TextFrame.TextRange.Text=$t;$a.TextFrame.TextRange.ParagraphFormat.Alignment=2;$a.TextFrame.TextRange.Font.Name='Microsoft YaHei';$a.TextFrame.TextRange.Font.Size=$fs;$a.TextFrame.TextRange.Font.Bold=-1;$a.TextFrame.TextRange.Font.Color.RGB=Rgb '#172033';return $a
}
function Text($s,[string]$n,[double]$x,[double]$y,[double]$w,[double]$h,[string]$t,[double]$fs=9,[string]$color='#475569'){
    $a=$s.Shapes.AddTextbox(1,$x,$y,$w,$h);$a.Name=$n;$a.TextFrame.VerticalAnchor=3;$a.TextFrame.MarginLeft=0;$a.TextFrame.MarginRight=0;$a.TextFrame.MarginTop=0;$a.TextFrame.MarginBottom=0
    $a.TextFrame.TextRange.Text=$t;$a.TextFrame.TextRange.ParagraphFormat.Alignment=2;$a.TextFrame.TextRange.Font.Name='Microsoft YaHei';$a.TextFrame.TextRange.Font.Size=$fs;$a.TextFrame.TextRange.Font.Bold=-1;$a.TextFrame.TextRange.Font.Color.RGB=Rgb $color;return $a
}
function Arrow($s,[string]$n,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[string]$color='#475569',[bool]$dash=$false,[int]$type=1){
    $a=$s.Shapes.AddConnector($type,$x1,$y1,$x2,$y2);$a.Name=$n;$a.Line.ForeColor.RGB=Rgb $color;$a.Line.Weight=1.5;if($dash){$a.Line.DashStyle=4};$a.Line.EndArrowheadStyle=3;return $a
}

$app=$null;$pres=$null
try{
    $app=New-Object -ComObject PowerPoint.Application;$app.Visible=-1
    $pres=$app.Presentations.Add();$pres.PageSetup.SlideWidth=960;$pres.PageSetup.SlideHeight=540
    $s=$pres.Slides.Add(1,12)

    Box $s '本地状态输入' 28 22 260 48 "本节点局部状态与协方差`nx_i，P_i，目标/航迹标识" '#EAF3FF' '#3979BD' 10.2 | Out-Null
    Box $s '邻星状态报告' 350 22 260 48 "邻星同目标状态报告`nx_j，P_j，来源与谱系" '#EAF8F0' '#3A8F66' 10.2 | Out-Null
    Box $s '星间相对观测' 672 22 260 48 "星间相对观测`nz_ij，R_ij，观测来源" '#FFF4DF' '#C47A19' 10.2 | Out-Null
    Box $s '校验与对齐' 280 98 400 48 "消息有效性校验与时间对齐`n目标身份、参考时刻、序列/版本、重复来源和消息年龄" '#F1F5F9' '#64748B' 9.7 | Out-Null
    Box $s '语义相关性判断' 355 171 250 70 "信息语义、来源谱系`n与相关性条件判断" '#F8FAFC' '#64748B' 11.0 4 | Out-Null

    Box $s 'Schmidt更新' 15 290 215 82 "Schmidt / 联合状态更新`n星间相对观测`n联合协方差与交叉相关已维护" '#EAF3FF' '#3979BD' 9.6 | Out-Null
    Box $s '精确协方差传输' 255 290 215 82 "精确协方差传输`n共同参考与误差传播可追溯`n恢复P_cc、P_ac后接续协同更新" '#EAF8F0' '#3A8F66' 9.3 | Out-Null
    Box $s 'CI一致性融合' 495 290 215 82 "CI一致性融合`n同一物理目标的多份估计`n交叉相关未知或难以可靠维护" '#FFF4DF' '#C47A19' 9.4 | Out-Null
    Box $s '拒绝与回退' 735 290 210 82 "拒绝融合 / 保守回退`n身份或谱系冲突、重复、过期`n忽略、重新同步或诊断" '#FFF0F0' '#B64A4A' 9.2 | Out-Null

    Arrow $s '本地输入到校验' 158 70 400 98 '#64748B' | Out-Null
    Arrow $s '状态报告到校验' 480 70 480 98 '#64748B' | Out-Null
    Arrow $s '相对观测到校验' 802 70 560 98 '#64748B' | Out-Null
    Arrow $s '校验到判断' 480 146 480 171 '#64748B' | Out-Null
    Arrow $s '判断到Schmidt' 395 224 122 290 '#3979BD' | Out-Null
    Arrow $s '判断到精确传输' 445 235 362 290 '#3A8F66' | Out-Null
    Arrow $s '判断到CI' 515 235 602 290 '#C47A19' | Out-Null
    Arrow $s '判断到拒绝' 565 224 840 290 '#B64A4A' | Out-Null
    Text $s 'Schmidt条件' 50 253 190 20 '相对观测且相关性已维护' 8.4 '#285F99' | Out-Null
    Text $s '精确传输条件' 285 253 170 20 '共同参考可追溯' 8.4 '#2E7455' | Out-Null
    Text $s 'CI条件' 515 253 180 20 '同目标、相关性未知' 8.4 '#985C12' | Out-Null
    Text $s '拒绝条件' 750 253 175 20 '语义或谱系不一致' 8.4 '#9A3F3F' | Out-Null

    Box $s '协同更新结果' 120 405 520 55 "协同状态更新结果`n状态、协方差、参考时刻、更新方式及已使用信息来源保持一致记录" '#EAF3FF' '#3979BD' 9.8 | Out-Null
    Box $s '异常同步结果' 700 405 230 55 "异常与同步处理结果`n拒绝原因、回退方式和重同步状态" '#F8FAFC' '#94A3B8' 9.2 | Out-Null
    Arrow $s 'Schmidt到结果' 122 372 240 405 '#3979BD' | Out-Null
    Arrow $s '精确传输到结果' 362 372 370 405 '#3A8F66' | Out-Null
    Arrow $s 'CI到结果' 602 372 520 405 '#C47A19' | Out-Null
    Arrow $s '拒绝到异常结果' 840 372 815 405 '#B64A4A' | Out-Null
    Text $s '精确传输接续说明' 220 375 255 18 '恢复相关性后可接续Schmidt更新' 8.2 '#2E7455' | Out-Null

    Box $s '原则说明' 135 493 690 30 '先校验语义、时间和信息来源，再选择相关性一致的协同方法；已使用信息不得经转发重复进入后验' '#F8FAFC' '#CBD5E1' 9.0 | Out-Null
    $pres.SaveAs($output,24)
}
finally{
    if($pres-ne$null){$pres.Close()};if($app-ne$null){$app.Quit()}
    if($pres-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($pres)};if($app-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)}
    [GC]::Collect();[GC]::WaitForPendingFinalizers()
}
Get-Item -LiteralPath $output | Select-Object FullName,Length,LastWriteTime
