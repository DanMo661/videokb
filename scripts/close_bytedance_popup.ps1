# bytedance:// 协议弹窗看门狗：发现标题含 bytedance 的可见窗口就发 WM_CLOSE
# 不改任何系统配置；停止 = 结束本进程（LF 换行会让 PS5.1 here-string 解析失败，必须 CRLF）
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public class WinEnum {
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr lp);
  public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lp);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr hWnd, StringBuilder sb, int max);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern IntPtr SendMessage(IntPtr hWnd, uint msg, IntPtr wp, IntPtr lp);
}
"@
$WM_CLOSE = 0x0010
Write-Output "watchdog running"
while ($true) {
  $cb = [WinEnum+EnumWindowsProc]{
    param($h, $l)
    if ([WinEnum]::IsWindowVisible($h)) {
      $sb = New-Object System.Text.StringBuilder 256
      [WinEnum]::GetWindowText($h, $sb, 256) | Out-Null
      if ($sb.ToString() -like "*bytedance*") {
        [WinEnum]::SendMessage($h, $WM_CLOSE, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
      }
    }
    return $true
  }
  [WinEnum]::EnumWindows($cb, [IntPtr]::Zero) | Out-Null
  Start-Sleep -Milliseconds 800
}
