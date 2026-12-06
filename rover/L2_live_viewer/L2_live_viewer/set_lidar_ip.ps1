# Set this PC's IP to 192.168.1.2/24 on the wired adapter the Unitree L2 is on,
# then ping the L2. Auto-elevates to Administrator (required to change IPs).

$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$isAdmin = (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Start-Process powershell -Verb RunAs -ArgumentList `
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`""
    exit
}

Write-Host "Looking for the wired adapter the LiDAR is on..."
$a = Get-NetAdapter | Where-Object {
    $_.Status -eq 'Up' -and
    $_.InterfaceDescription -notmatch 'Wi-?Fi|Wireless|Loopback|Bluetooth|Virtual|VPN|WAN|Hyper-V'
} | Select-Object -First 1

if (-not $a) {
    Write-Host ""
    Write-Host "No wired adapter is 'Up'." -ForegroundColor Yellow
    Write-Host "Plug the L2 Ethernet into this PC AND give the L2 its 12V power, then run this again."
    Read-Host "Press Enter to close"; exit 1
}

Write-Host ("Using adapter: {0}  ({1})" -f $a.Name, $a.InterfaceDescription) -ForegroundColor Cyan

# remove any stale 192.168.1.2 (on any adapter), then set it on this one
Get-NetIPAddress -IPAddress 192.168.1.2 -ErrorAction SilentlyContinue |
    Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
try {
    New-NetIPAddress -InterfaceAlias $a.Name -IPAddress 192.168.1.2 -PrefixLength 24 -ErrorAction Stop | Out-Null
} catch {
    Write-Host "Could not set the IP: $($_.Exception.Message)" -ForegroundColor Red
    Read-Host "Press Enter to close"; exit 1
}

Write-Host "Set 192.168.1.2/24. Pinging the L2 at 192.168.1.62 ..."
if (Test-Connection 192.168.1.62 -Count 3 -Quiet) {
    Write-Host "SUCCESS: L2 is reachable. Now run start.bat." -ForegroundColor Green
} else {
    Write-Host "IP set, but the L2 is not responding yet." -ForegroundColor Yellow
    Write-Host "Check the L2 is powered (12V) and the cable is in this adapter."
}
Read-Host "Press Enter to close"
