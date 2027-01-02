# Lit les composants de ce PC (Windows) pour remplir la configuration du calculateur de vitesse LLM.
#   irm https://alaneo974.github.io/calcul-vitesse-llm/detecter.ps1 | iex
# Sans droits administrateur, sans rien installer, sans rien ecrire sur le disque, sans rien envoyer.
# Le resultat est mis dans le lien de la page, apres le "#" : le navigateur garde cette partie pour lui.
# Ce qui n'est pas trouve vaut null. Le format est decrit dans detection.js.
# Fichier en ASCII pur, pour Windows PowerShell 5.1 : dans les textes, \u00e9 est un e accent aigu.
# Chaque lecture nomme ses champs (-Property, -Name, -KeyName) : rien d'autre n'est lu.
& {
  Set-StrictMode -Off
  $ErrorActionPreference = 'SilentlyContinue'
  $page = 'https://alaneo974.github.io/calcul-vitesse-llm/'

  function Say($text, $value = '') { Write-Host ([regex]::Unescape($text) + $value) }
  function Get-Name($text) { $t = ("$text" -replace '[<>\p{C}]', '' -replace '\s+', ' ').Trim(); if ($t.Length -gt 120) { $t = $t.Substring(0, 120) }; if ($t) { $t } }
  function Get-Number($text) { $n = 0; if ([int]::TryParse("$text".Trim(), [ref]$n) -and $n -gt 0) { $n } }
  function Get-Lower($a, $b) { if ($null -eq $a) { $b } elseif ($null -eq $b -or $a -le $b) { $a } else { $b } }

  # Liaison PCIe maximale d'un appareil a sa place : la plus lente entre lui et le processeur.
  # On lit le maximum, pas l'etat du moment : au repos, une carte redescend en PCIe 1.0.
  function Get-Link($id) {
    $gen = $null; $lanes = $null; $bus = $null
    for ($i = 0; $i -lt 12 -and "$id" -like 'PCI\*'; $i++) {
      $p = @{}
      foreach ($x in @(Get-PnpDeviceProperty -InstanceId $id -KeyName 'DEVPKEY_PciDevice_MaxLinkSpeed', 'DEVPKEY_PciDevice_MaxLinkWidth', 'DEVPKEY_Device_BusNumber', 'DEVPKEY_Device_Parent')) { if ($x) { $p[$x.KeyName] = $x.Data } }
      $speed = $p['DEVPKEY_PciDevice_MaxLinkSpeed']; $width = $p['DEVPKEY_PciDevice_MaxLinkWidth']
      if ($i -eq 0) { $bus = $p['DEVPKEY_Device_BusNumber'] }
      if ($speed -ge 1 -and $speed -le 6 -and $width -ge 1 -and $width -le 32) { $gen = Get-Lower $gen ([int]$speed); $lanes = Get-Lower $lanes ([int]$width) }
      $id = $p['DEVPKEY_Device_Parent']
    }
    @{ gen = $gen; lanes = $lanes; bus = $bus }
  }

  # Memoire d'une carte : le registre, car AdapterRAM s'arrete a 4 Go.
  function Get-CardMemory($video) {
    $driver = (Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Enum\$($video.PNPDeviceID)" -Name 'Driver').Driver
    if ($driver) { $size = (Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\Class\$driver" -Name 'HardwareInformation.qwMemorySize').'HardwareInformation.qwMemorySize' }
    if ($size -is [byte[]] -and $size.Length -ge 8) { $size = [BitConverter]::ToInt64($size, 0) }
    if (-not ($size -gt 0) -and $video.AdapterRAM -gt 0 -and $video.AdapterRAM -lt 4293918720) { $size = $video.AdapterRAM }
    if ($size -gt 0) { [math]::Round($size / 1GB, 2) }
  }

  # Regroupe les elements identiques, avec leur nombre.
  function Get-Grouped($items) {
    $items | Group-Object { ConvertTo-Json -InputObject $_ -Compress } | ForEach-Object {
      $o = [ordered]@{ n = $_.Count }; $first = $_.Group[0]
      foreach ($k in $first.Keys) { $o[$k] = $first[$k] }
      $o
    }
  }

  function Find-Gpu {
    $videos = @(Get-CimInstance Win32_VideoController -Property Name, PNPDeviceID, AdapterRAM | Where-Object { $_.PNPDeviceID -match '^PCI\\VEN_(10DE|1002|8086)' }) # ni carte virtuelle, ni puce d'affichage de serveur
    $smi = (Get-Command nvidia-smi -CommandType Application | Select-Object -First 1).Source
    if (-not $smi -and $env:ProgramFiles) { $smi = Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'; if (-not (Test-Path -LiteralPath $smi)) { $smi = $null } }
    $nvidia = @()
    if ($smi) {
      $links = @($videos | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' } | ForEach-Object { Get-Link $_.PNPDeviceID })
      $lines = @(& $smi '--query-gpu=pci.bus_id,memory.total,pcie.link.gen.max,pcie.link.width.max,name' '--format=csv,noheader,nounits' 2>$null)
      if ($LASTEXITCODE -eq 0) {
        $nvidia = @(foreach ($line in $lines) {
          $f = "$line".Split(',', 5)
          if ($f.Count -lt 5) { continue }
          $bus = $null; if ($f[0] -match ':([0-9a-f]{2}):') { $bus = [Convert]::ToInt32($Matches[1], 16) }
          $link = $links | Where-Object { $null -ne $_.bus -and $_.bus -eq $bus } | Select-Object -First 1
          $mem = Get-Number $f[1]; if ($mem) { $mem = [math]::Round($mem / 1024, 2) }
          [ordered]@{ name = Get-Name $f[4]; mem = $mem; gen = Get-Lower (Get-Number $f[2]) $link.gen; lanes = Get-Lower (Get-Number $f[3]) $link.lanes }
        })
      }
    }
    $nvidia
    foreach ($v in $videos) {
      if ($nvidia.Count -and $v.PNPDeviceID -match 'VEN_10DE') { continue }
      $name = Get-Name $v.Name; if (-not $name) { continue }
      $link = Get-Link $v.PNPDeviceID
      [ordered]@{ name = $name; mem = Get-CardMemory $v; gen = $link.gen; lanes = $link.lanes }
    }
  }

  function Find-Cpu {
    $all = @(Get-CimInstance Win32_Processor -Property Name, NumberOfCores, MaxClockSpeed | Where-Object { $_ })
    if (-not $all.Count) { return }
    $isa = $null
    # Connu seulement avec PowerShell 7.4 ou plus recent.
    $avx512 = 'System.Runtime.Intrinsics.X86.Avx512F' -as [type]; $avx2 = 'System.Runtime.Intrinsics.X86.Avx2' -as [type]; $avx = 'System.Runtime.Intrinsics.X86.Avx' -as [type]
    if ($avx512) { if ($avx512::IsSupported) { $isa = 64 } elseif ($avx2::IsSupported) { $isa = 32 } elseif ($avx::IsSupported) { $isa = 16 } }
    $cores = ($all | Measure-Object NumberOfCores -Sum).Sum; $mhz = $all[0].MaxClockSpeed
    [ordered]@{ name = Get-Name $all[0].Name; cores = $(if ($cores -gt 0) { [int]$cores }); ghz = $(if ($mhz -gt 0) { [math]::Round($mhz / 1000, 2) }); sockets = $all.Count; isa = $isa }
  }

  function Find-Ram {
    $sticks = @(Get-CimInstance Win32_PhysicalMemory -Property Capacity, ConfiguredClockSpeed, SMBIOSMemoryType, TypeDetail | Where-Object { $_.Capacity -gt 0 })
    $arrays = @(Get-CimInstance Win32_PhysicalMemoryArray -Property Use, MemoryDevices, MaxCapacity, MaxCapacityEx | Where-Object { $_.Use -eq 3 })
    $gib = $null; $mts = $null; $type = $null; $server = $null; $slots = 0; $max = 0
    if ($sticks.Count) {
      $gib = [math]::Round(($sticks | Measure-Object Capacity -Sum).Sum / 1GB, 2)
      $speeds = @($sticks | ForEach-Object { $_.ConfiguredClockSpeed } | Where-Object { $_ -gt 0 })
      if ($speeds.Count) { $mts = [int]($speeds | Measure-Object -Minimum).Minimum }
      $type = @{ 24 = 'DDR3'; 26 = 'DDR4'; 29 = 'LPDDR3'; 30 = 'LPDDR4'; 34 = 'DDR5'; 35 = 'LPDDR5' }[[int]$sticks[0].SMBIOSMemoryType]
      $detail = [int]$sticks[0].TypeDetail
      if ($detail -band 0xA000) { $server = $true } elseif ($detail -band 0x4000) { $server = $false }
    } else {
      $seen = (Get-CimInstance Win32_ComputerSystem -Property TotalPhysicalMemory).TotalPhysicalMemory
      if ($seen -gt 0) { $gib = [math]::Round($seen / 1GB, 2) }
    }
    foreach ($a in $arrays) { $slots += [int]$a.MemoryDevices; $max += $(if ($a.MaxCapacityEx -gt 0) { $a.MaxCapacityEx } else { [double]$a.MaxCapacity }) / 1MB }
    if ($null -eq $gib -and -not $slots) { return }
    [ordered]@{ gib = $gib; mts = $mts; type = $type; sticks = $(if ($sticks.Count) { $sticks.Count }); slots = $(if ($slots -gt 0) { $slots }); max = $(if ($max -ge 1) { [math]::Round($max) }); server = $server }
  }

  # Renvoie aussi $false si les disques sont lisibles, pour distinguer "aucun SSD" de "inconnu".
  function Find-Ssd {
    $disks = @(Get-CimInstance -Namespace root/Microsoft/Windows/Storage -ClassName MSFT_PhysicalDisk -Property BusType, MediaType | Where-Object { $_ })
    $nvme = @(Get-CimInstance Win32_PnPEntity -Filter "PNPDeviceID LIKE 'PCI%'" -Property PNPDeviceID, CompatibleID | Where-Object { @($_.CompatibleID) -match 'CC_010802' })
    if ($disks.Count) { $false }
    foreach ($c in $nvme) { $link = Get-Link $c.PNPDeviceID; [ordered]@{ bus = 'nvme'; gen = $link.gen; lanes = $link.lanes } }
    foreach ($d in $disks) {
      if ($d.BusType -eq 17) { if (-not $nvme.Count) { [ordered]@{ bus = 'nvme'; gen = $null; lanes = $null } } }
      elseif ($d.MediaType -eq 4 -and $d.BusType -eq 11) { [ordered]@{ bus = 'sata'; gen = $null; lanes = $null } }
      elseif ($d.MediaType -eq 4 -and $d.BusType -ne 7 -and -not $nvme.Count) { [ordered]@{ bus = $null; gen = $null; lanes = $null } } # RAID, SAS...
    }
  }

  # Affiche en clair ce qui part dans le lien.
  function Show-Found($title, $items) {
    if ($null -eq $items) { Say "  $title : illisible ici"; return }
    if (-not @($items).Count) { Say "  $title : rien trouv\u00e9"; return }
    $labels = @{ mem = '{0} Go'; gen = 'PCIe {0}.0'; lanes = 'x{0}'; cores = '{0} c\u0153urs'; ghz = '{0} GHz'; sockets = '{0} processeur(s)'; gib = '{0} Go'; mts = '{0} MT/s'; sticks = '{0} barrette(s)'; slots = '{0} emplacements'; max = '{0} Go au maximum' }
    $sets = @{ 16 = 'AVX'; 32 = 'AVX2'; 64 = 'AVX-512' }
    foreach ($o in @($items)) {
      $words = @(foreach ($k in $o.Keys) {
        $v = $o[$k]; if ($null -eq $v -or $k -eq 'n' -or ($k -eq 'server' -and -not $v)) { continue }
        if ($k -eq 'server') { 'barrettes serveur' } elseif ($k -eq 'isa') { $sets[[int]$v] } elseif ($k -eq 'bus') { @{ nvme = 'NVMe'; sata = 'SATA' }[$v] } elseif ($labels[$k]) { [regex]::Unescape($labels[$k]) -f $v } else { "$v" }
      })
      $count = ''; if ($o['n'] -gt 1) { $count = "$($o['n']) x " }
      if (-not $words.Count) { $words = @('type inconnu') }
      Say "  $title : " ($count + ($words -join ', '))
    }
  }

  Say "\nD\u00e9tection des composants de ce PC\n"
  Say "Ce programme va lire :"
  Say "  - les cartes graphiques : nom, m\u00e9moire, liaison PCIe ;"
  Say "  - le processeur : nom, c\u0153urs, fr\u00e9quence, instructions ;"
  Say "  - la RAM : quantit\u00e9, d\u00e9bit, barrettes, emplacements ;"
  Say "  - les SSD : type et liaison PCIe ;"
  Say "  - si c'est un PC portable ou non."
  Say "Il ne lit rien d'autre : ni fichiers, ni nom, ni num\u00e9ro de s\u00e9rie, ni adresse."
  Say "Rien n'est envoy\u00e9. Le r\u00e9sultat s'affiche ici, puis s'ouvre dans votre navigateur.\n"
  $answer = Read-Host 'Continuer ? [o/N]'
  if ("$answer".Trim() -notmatch '^(o|oui|y|yes)$') { Say "Arr\u00eat. Rien n'a \u00e9t\u00e9 lu."; return }

  $gpus = @(Get-Grouped @(Find-Gpu))
  if (-not $gpus.Count -and -not @(Get-CimInstance Win32_VideoController -Property Name | Where-Object { $_ }).Count) { $gpus = $null }
  $cpu = Find-Cpu
  $ram = Find-Ram
  $found = @(Find-Ssd); $ssds = $null
  if ($found.Count) { $ssds = @(Get-Grouped @($found | Where-Object { $_ })) }
  $laptop = $null
  $chassis = @((Get-CimInstance Win32_SystemEnclosure -Property ChassisTypes).ChassisTypes)
  if ($chassis | Where-Object { 8, 9, 10, 14, 30, 31, 32 -contains $_ }) { $laptop = $true } elseif ($chassis | Where-Object { 3, 4, 5, 6, 7, 13, 15, 16, 17, 23, 24, 35 -contains $_ }) { $laptop = $false }

  Say "\nTrouv\u00e9 :"
  Show-Found 'Carte graphique' $gpus
  Show-Found 'Processeur' $cpu
  Show-Found 'RAM' $ram
  Show-Found 'SSD' $ssds

  $json = ConvertTo-Json -InputObject ([ordered]@{ v = 1; laptop = $laptop; gpus = $gpus; cpu = $cpu; ram = $ram; ssds = $ssds }) -Compress -Depth 5
  $url = $page + '#pc=' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)).TrimEnd('=').Replace('+', '-').Replace('/', '_')
  $open = $true
  try { Start-Process $url -ErrorAction Stop } catch { $open = $false }
  if ($open) { Say "\nLa page s'ouvre dans votre navigateur. Sinon, ouvrez ce lien, ou collez-le dans la page :\n" } else { Say "\nOuvrez ce lien dans votre navigateur, ou collez-le dans la page :\n" }
  Say '' "$url`n"
}
