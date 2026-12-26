$ErrorActionPreference='Stop'
$dir=Join-Path (Get-Location).Path 'docs\images'
$output=Join-Path $dir '图5-3_基于GNN_PPO的星群智能拓扑决策流程图_可编辑.pptx'
function Rgb([string]$h){$v=$h.TrimStart('#');$r=[Convert]::ToInt32($v.Substring(0,2),16);$g=[Convert]::ToInt32($v.Substring(2,2),16);$b=[Convert]::ToInt32($v.Substring(4,2),16);return $r+256*$g+65536*$b}
function Box($s,[string]$n,[double]$x,[double]$y,[double]$w,[double]$h,[string]$t,[string]$fill,[string]$line,[double]$fs=10,[int]$type=5){$a=$s.Shapes.AddShape($type,$x,$y,$w,$h);$a.Name=$n;$a.Fill.ForeColor.RGB=Rgb $fill;$a.Fill.Solid();$a.Line.ForeColor.RGB=Rgb $line;$a.Line.Weight=1.5;$a.TextFrame.MarginLeft=4;$a.TextFrame.MarginRight=4;$a.TextFrame.MarginTop=2;$a.TextFrame.MarginBottom=2;$a.TextFrame.VerticalAnchor=3;$a.TextFrame.TextRange.Text=$t;$a.TextFrame.TextRange.ParagraphFormat.Alignment=2;$a.TextFrame.TextRange.Font.Name='Microsoft YaHei';$a.TextFrame.TextRange.Font.Size=$fs;$a.TextFrame.TextRange.Font.Bold=-1;$a.TextFrame.TextRange.Font.Color.RGB=Rgb '#172033';return $a}
function Text($s,[string]$n,[double]$x,[double]$y,[double]$w,[double]$h,[string]$t,[double]$fs=8.5,[string]$color='#475569'){$a=$s.Shapes.AddTextbox(1,$x,$y,$w,$h);$a.Name=$n;$a.TextFrame.VerticalAnchor=3;$a.TextFrame.MarginLeft=0;$a.TextFrame.MarginRight=0;$a.TextFrame.MarginTop=0;$a.TextFrame.MarginBottom=0;$a.TextFrame.TextRange.Text=$t;$a.TextFrame.TextRange.ParagraphFormat.Alignment=2;$a.TextFrame.TextRange.Font.Name='Microsoft YaHei';$a.TextFrame.TextRange.Font.Size=$fs;$a.TextFrame.TextRange.Font.Bold=-1;$a.TextFrame.TextRange.Font.Color.RGB=Rgb $color;return $a}
function Arrow($s,[string]$n,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[string]$color='#475569',[bool]$dash=$false,[int]$type=1){$a=$s.Shapes.AddConnector($type,$x1,$y1,$x2,$y2);$a.Name=$n;$a.Line.ForeColor.RGB=Rgb $color;$a.Line.Weight=1.5;if($dash){$a.Line.DashStyle=4};$a.Line.EndArrowheadStyle=3;return $a}

$app=$null;$pres=$null
try{
    $app=New-Object -ComObject PowerPoint.Application;$app.Visible=-1
    $pres=$app.Presentations.Add();$pres.PageSetup.SlideWidth=960;$pres.PageSetup.SlideHeight=540;$s=$pres.Slides.Add(1,12)
    Box $s '节点输入' 22 18 270 52 "节点估计与感知特征`n状态/协方差、模态质量、信息年龄与健康状态" '#EAF3FF' '#3979BD' 9.3 | Out-Null
    Box $s '链路输入' 345 18 270 52 "链路与通信特征`n可见性、时延、丢包、带宽与信息收益" '#EAF8F0' '#3A8F66' 9.3 | Out-Null
    Box $s '约束输入' 668 18 270 52 "拓扑与任务约束`n当前拓扑、资源预算、驻留时间和切换限制" '#FFF4DF' '#C47A19' 9.3 | Out-Null
    Box $s '候选图与动作集' 245 98 470 50 "候选协同图与合法动作集合`n剔除不可见、失联、过期和超出资源约束的节点与链路" '#F1F5F9' '#64748B' 9.5 | Out-Null
    Box $s '确定性策略' 30 180 275 70 "确定性拓扑策略（工程基线）`n优先保留有效旧边，按信息收益、通信质量和切换代价选择合法链路" '#EAF3FF' '#3979BD' 9.0 | Out-Null
    Box $s 'GNN表征' 365 180 190 58 "GNN图结构表征（可选）`n聚合节点、链路与全局拓扑特征" '#F4ECFF' '#8557B5' 8.9 | Out-Null
    Box $s 'PPO动作' 625 180 190 58 "PPO策略动作（可选）`n保持 / 增加 / 移除 / 交换链路" '#F4ECFF' '#8557B5' 8.9 | Out-Null
    Box $s '安全检查' 390 275 285 90 "合法性掩码与安全检查`n可见性·连接性·带宽·切换预算`n驻留时间·NIS风险·重同步预算" '#FFFDF8' '#C47A19' 8.8 4 | Out-Null
    Box $s '确定性回退' 35 325 250 48 "未启用 / 低置信度 / 动作非法`n采用确定性策略安全回退" '#EAF3FF' '#3979BD' 9.0 | Out-Null
    Box $s '学习动作执行' 720 325 210 48 '执行通过检查的学习型动作' '#F4ECFF' '#8557B5' 9.4 | Out-Null
    Box $s '拓扑资源配置' 350 390 300 52 "协同拓扑与通信资源配置`n确定协同邻居、消息优先级和资源分配" '#EAF8F0' '#3A8F66' 9.4 | Out-Null
    Box $s '确定性估计' 290 458 420 42 "确定性协同估计：Schmidt、精确协方差传输或CI" '#EAF3FF' '#3979BD' 9.2 | Out-Null
    Box $s '诊断' 22 458 220 42 '估计质量与资源代价诊断' '#F8FAFC' '#94A3B8' 9.2 | Out-Null
    Box $s '边界说明' 245 510 693 24 'GNN/PPO只配置拓扑与通信资源，不直接修改目标状态、协方差和滤波增益' '#F8FAFC' '#CBD5E1' 8.8 | Out-Null

    Arrow $s '节点输入到候选图' 157 70 390 98 '#64748B' | Out-Null;Arrow $s '链路输入到候选图' 480 70 480 98 '#64748B' | Out-Null;Arrow $s '约束输入到候选图' 803 70 570 98 '#64748B' | Out-Null
    Arrow $s '候选图到确定性策略' 350 148 168 180 '#3979BD' | Out-Null;Arrow $s '候选图到GNN' 525 148 460 180 '#8557B5' | Out-Null;Arrow $s 'GNN到PPO' 555 209 625 209 '#8557B5' | Out-Null
    Arrow $s '确定性策略到安全检查' 168 250 430 300 '#3979BD' | Out-Null;Arrow $s 'PPO到安全检查' 720 238 630 285 '#8557B5' | Out-Null
    Text $s '基线动作标签' 245 255 135 18 '基线候选动作' 8.2 '#285F99' | Out-Null;Text $s '学习动作标签' 605 248 135 18 '学习型候选动作' 8.2 '#6F4799' | Out-Null
    Arrow $s '安全检查到回退' 435 345 285 350 '#3979BD' | Out-Null;Arrow $s '安全检查到学习动作' 650 345 720 350 '#8557B5' | Out-Null
    Text $s '回退标签' 300 344 120 18 '回退或采用基线' 8.0 '#285F99' | Out-Null;Text $s '通过标签' 655 325 110 18 '学习动作通过' 8.0 '#6F4799' | Out-Null
    Arrow $s '回退到拓扑配置' 160 373 410 390 '#3979BD' | Out-Null;Arrow $s '学习动作到拓扑配置' 825 373 590 390 '#8557B5' | Out-Null
    Arrow $s '拓扑配置到估计' 500 442 500 458 '#3A8F66' | Out-Null;Arrow $s '估计到诊断' 290 479 242 479 '#64748B' | Out-Null
    Arrow $s '诊断反馈到候选图' 132 458 245 123 '#64748B' $true 3 | Out-Null
    Text $s '下一周期标签' 115 275 125 18 '下一决策周期反馈' 8.0 '#526174' | Out-Null
    $pres.SaveAs($output,24)
}
finally{if($pres-ne$null){$pres.Close()};if($app-ne$null){$app.Quit()};if($pres-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($pres)};if($app-ne$null){[void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)};[GC]::Collect();[GC]::WaitForPendingFinalizers()}
Get-Item -LiteralPath $output | Select-Object FullName,Length,LastWriteTime
