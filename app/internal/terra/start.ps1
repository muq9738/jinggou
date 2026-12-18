$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
try {
    Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, WindowsBase
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class TerraWindow {
    [StructLayout(LayoutKind.Sequential)] public struct Point { public int x,y; }
    [DllImport("user32")] public static extern IntPtr WindowFromPoint(Point p);
    [DllImport("user32")] public static extern IntPtr GetAncestor(IntPtr h, uint flags);
    [DllImport("user32")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32")] public static extern bool ShowWindow(IntPtr h, int command);
    [DllImport("user32")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32")] public static extern void mouse_event(uint flags,uint x,uint y,uint data,UIntPtr extra);
}
'@
    $ae = [System.Windows.Automation.AutomationElement]
    $scope = [System.Windows.Automation.TreeScope]::Descendants
    $children = [System.Windows.Automation.TreeScope]::Children
    $desktop = $ae::RootElement
    function Condition($property, $value) {
        New-Object System.Windows.Automation.PropertyCondition($property, $value)
    }
    function AwaitElement($description, [scriptblock]$probe) {
        $deadline = [DateTime]::UtcNow.AddSeconds(12)
        do {
            try { $found = & $probe; if ($null -ne $found) { return $found } }
            catch [System.Windows.Automation.ElementNotAvailableException] { }
            Start-Sleep -Milliseconds 250
        } while ([DateTime]::UtcNow -lt $deadline)
        throw "未找到 $description，请检查 DJI Terra 当前页面。"
    }
    function Named($label) {
        foreach ($e in $window.FindAll($scope,(Condition $ae::NameProperty $label))) {
            if ($e.Current.IsEnabled -and !$e.Current.IsOffscreen) { return $e }
        }
    }
    function Click($element) {
        $pattern = $null
        if ($element.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern,[ref]$pattern)) {
            $pattern.Invoke(); return
        }
        $point = $element.GetClickablePoint()
        $p = New-Object TerraWindow+Point
        $p.x = [int]$point.X; $p.y = [int]$point.Y
        $root = [TerraWindow]::GetAncestor([TerraWindow]::WindowFromPoint($p),2)
        if ($root -ne $hwnd) { throw 'Terra 控件被其他窗口遮挡' }
        if (![TerraWindow]::SetCursorPos($p.x,$p.y)) { throw '无法定位 Terra 控件' }
        [TerraWindow]::mouse_event(2,0,0,0,[UIntPtr]::Zero)
        [TerraWindow]::mouse_event(4,0,0,0,[UIntPtr]::Zero)
    }
    function ClickNamed($label) { Click (AwaitElement $label { Named $label }) }
    function SetText($element, $value) {
        $pattern = $element.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        $pattern.SetValue($value)
        if ($pattern.Current.Value -ne $value) { throw 'Terra 输入值校验失败' }
    }
    $windows = @($desktop.FindAll($children,(Condition $ae::NameProperty 'DJI Terra')) | Where-Object { $_.Current.ClassName -eq 'Chrome_WidgetWin_1' })
    if ($windows.Count -ne 1) { throw '请在当前 Windows 桌面打开一个 DJI Terra 窗口，并进入中文主页。' }
    $window = $windows[0]
    $hwnd = [IntPtr]$window.Current.NativeWindowHandle
    [void][TerraWindow]::ShowWindow($hwnd,3)
    [void][TerraWindow]::SetForegroundWindow($hwnd)
    ClickNamed '新建任务'
    ClickNamed '可见光'
    $nameField = AwaitElement '任务名称输入框' {
        $fields = @($window.FindAll($scope,(Condition $ae::ControlTypeProperty ([System.Windows.Automation.ControlType]::Edit))) | Where-Object { !$_.Current.IsOffscreen -and $_.Current.IsEnabled })
        if ($fields.Count -eq 1) { return $fields[0] }
        foreach ($field in $fields) { if ($field.Current.Name -match '任务名') { return $field } }
    }
    SetText $nameField $env:JINGGOU_TERRA_NAME
    ClickNamed '确定'
    ClickNamed '选择文件夹'
    $dialog = AwaitElement 'Terra 文件夹选择窗口' {
        foreach ($d in $desktop.FindAll($children,(Condition $ae::ClassNameProperty '#32770'))) {
            if ($d.Current.ProcessId -eq $window.Current.ProcessId -and !$d.Current.IsOffscreen) { return $d }
        }
        return $window.FindFirst($scope,(Condition $ae::ClassNameProperty '#32770'))
    }
    $folder = AwaitElement '文件夹路径输入框' { $dialog.FindFirst($scope,(Condition $ae::AutomationIdProperty '1152')) }
    SetText $folder $env:JINGGOU_TERRA_PHOTOS
    $accept = AwaitElement '选择文件夹按钮' { $dialog.FindFirst($scope,(Condition $ae::AutomationIdProperty '1')) }
    $accept.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    ClickNamed '开始重建'
    try {
        $null = AwaitElement '重建启动后的返回主页按钮' {
            if ($null -eq (Named '开始重建')) { return (Named '返回主页') }
        }
    }
    catch { throw '已点击开始重建，未能确认 Terra 状态。请在 Terra 中检查任务后再决定是否重试。' }
} catch {
    [Console]::WriteLine($_.Exception.Message)
    exit 1
}
