# Run once without arguments for the blind set. Reserve -Confirmation for the second set.
param([switch]$Confirmation)

$ErrorActionPreference = "Stop"
if ($Confirmation) {
    $sentences = @(
        "围裙挂在哪儿？",
        "把字写大一些吧。",
        "你听见门铃响了几次？",
        "别忘了，明天要换新的日历。",
        "售票处旁边的电子屏上显示着下一场电影的时间。",
        "桌上的茉莉花已经开了好几朵，淡淡的香味飘到了走廊里。"
    )
} else {
    $sentences = @(
        "泡好这壶茶了吗？",
        "正好赶上末班车。",
        "是你把书签夹在这里的吗？",
        "先洗手，然后帮我摆好碗筷。",
        "昨天下午我在操场边捡到了一支银色的钢笔。",
        "穿过长长的隧道之后，远处连绵的雪山忽然出现在眼前。"
    )
}
& (Join-Path $PSScriptRoot "make_t8_voices.ps1") -Confirmation:$Confirmation -T9Sentences $sentences
