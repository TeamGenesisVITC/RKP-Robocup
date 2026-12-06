# Switch wired adapters for this two-NIC setup:
#   -Mode lidar   : the L2's USB GbE dongle gets static 192.168.1.2/24
#   -Mode office  : the built-in PCIe GbE gets DHCP (office LAN)
# The two adapters are independent: the L2 can stay live on the USB dongle
# while the office cable uses the built-in port.
# Optional -InterfaceAlias forces an adapter (e.g. "Ethernet 3").
param(
    [ValidateSet('lidar','office')][string]$Mode = 'lidar',
    [string]$InterfaceAlias = ''
)

$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$isAdmin = (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    $a = @('-NoProfile','-ExecutionPolicy','Bypass','-File',"`"$PSCommandPath`"",'-Mode',$Mode)
    if ($InterfaceAlias) { $a += @('-InterfaceAlias', $InterfaceAlias) }
    Start-Process powershell -Verb RunAs -ArgumentList $a
    exit
}

function Pick-Adapter([string]$pattern, [string]$excludePattern) {
    Get-NetAdapter | Where-Object {
        $_.Status -eq 'Up' -and
        $_.InterfaceDescription -notmatch 'Wi-?Fi|Wireless|Loopback|Bluetooth|Virtual|VPN|WAN|Hyper-V' -and
        $_.InterfaceDescription -match $pattern -and
        ($excludePattern -eq '' -or $_.InterfaceDescription -notmatch $excludePattern)
    } | Select-Object -First 1
}

if ($InterfaceAlias) {
    $a = Get-NetAdapter -Name $InterfaceAlias -ErrorAction SilentlyContinue
} elseif ($Mode -eq 'lidar') {
    # The L2 is on the Realtek USB GbE dongle (RTL8153); prefer it.
    $a = Pick-Adapter 'USB.*GbE|RTL8153|USB.*Ethernet' ''
    # no USB dongle: the L2 can be on the built-in PCIe port, so use any wired NIC
    if (-not $a) { $a = Pick-Adapter 'GbE|Ethernet' '' }
} else {
    # Office LAN on the built-in Realtek PCIe port; never the USB dongle.
    $a = Pick-Adapter 'PCIe.*GbE|Realtek PCIe' 'USB'
    if (-not $a) { $a = Pick-Adapter 'GbE|Ethernet' 'USB' }
}

if (-not $a) {
    Write-Host "No suitable wired adapter is Up. Plug the cable first." -ForegroundColor Yellow
    exit 1
}
Write-Host ("Mode {0} -> {1} ({2})" -f $Mode, $a.Name, $a.InterfaceDescription) -ForegroundColor Cyan

if ($Mode -eq 'lidar') {
    # Only this adapter loses the static address; the office NIC is untouched.
    Get-NetIPAddress -InterfaceAlias $a.Name -IPAddress 192.168.1.2 -ErrorAction SilentlyContinue |
        Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
    Set-NetIPInterface -InterfaceAlias $a.Name -Dhcp Disabled -ErrorAction SilentlyContinue
    New-NetIPAddress -InterfaceAlias $a.Name -IPAddress 192.168.1.2 -PrefixLength 24 | Out-Null
    Write-Host "L2 mode: 192.168.1.2/24 on $($a.Name)." -ForegroundColor Green
    if (Test-Connection 192.168.1.62 -Count 2 -Quiet) {
        Write-Host "L2 responds at 192.168.1.62 - the 8098 bridge can stream." -ForegroundColor Green
    } else {
        Write-Host "L2 does not respond: cable to the L2 and 12 V?" -ForegroundColor Yellow
    }
} else {
    Get-NetIPAddress -InterfaceAlias $a.Name -IPAddress 192.168.1.2 -ErrorAction SilentlyContinue |
        Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
    Set-NetIPInterface -InterfaceAlias $a.Name -Dhcp Enabled -ErrorAction SilentlyContinue
    ipconfig /renew "$($a.Name)" | Out-Null
    $addr = (Get-NetIPAddress -InterfaceAlias $a.Name -AddressFamily IPv4 -ErrorAction SilentlyContinue |
             Where-Object { $_.IPAddress -notlike '169.254*' } | Select-Object -First 1).IPAddress
    if ($addr) {
        Write-Host "Office mode: DHCP $addr on $($a.Name). The L2 dongle is untouched." -ForegroundColor Green
    } else {
        Write-Host "DHCP gave no address; the office port may need a static config from IT." -ForegroundColor Yellow
    }
}
