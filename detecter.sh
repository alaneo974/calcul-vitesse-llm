#!/bin/sh
# Lit les composants de ce PC (Linux) pour remplir la configuration du calculateur de vitesse LLM.
#   curl -fsSL https://alaneo974.github.io/calcul-vitesse-llm/detecter.sh | sh
# Sans droits administrateur, sans rien installer, sans rien écrire sur le disque, sans rien envoyer.
# Le résultat est mis dans le lien de la page, après le « # » : le navigateur garde cette partie pour lui.
# Ce qui n'est pas trouvé vaut null. Le format est décrit dans detection.js.

PAGE='https://alaneo974.github.io/calcul-vitesse-llm/'
SYS=/sys
PROC=/proc

say() { printf '%s\n' "$@"; }

# Texte sûr : ASCII, sans guillemet, barre oblique inverse ni chevron. Il peut alors entrer tel quel dans le JSON.
tidy() { tr -cd '\040-\176' | tr -d '"<>\\' | sed 's/  */ /g; s/^ //; s/ $//'; }
gpu_name() { say "$1" | tr '|' ' ' | tidy | cut -c1-120; }

# Liaison PCIe maximale d'un appareil à sa place : la plus lente entre lui et le processeur. Affiche « génération lignes ».
# On lit le maximum, pas l'état du moment : au repos, une carte redescend en PCIe 1.0.
link() {
  dir=$1 gen='' lanes=''
  while [ "${dir#"$SYS"/devices/}" != "$dir" ]; do
    speed='' width=''
    [ -r "$dir/max_link_speed" ] && speed=$(cat "$dir/max_link_speed" 2>/dev/null)
    [ -r "$dir/max_link_width" ] && width=$(cat "$dir/max_link_width" 2>/dev/null)
    case $speed in 2.5*) speed=1 ;; 5*) speed=2 ;; 8*) speed=3 ;; 16*) speed=4 ;; 32*) speed=5 ;; 64*) speed=6 ;; *) speed='' ;; esac
    case $width in 1 | 2 | 4 | 8 | 12 | 16 | 32) ;; *) width='' ;; esac
    if [ -n "$speed" ] && [ -n "$width" ]; then
      if [ -z "$gen" ] || [ "$speed" -lt "$gen" ]; then gen=$speed; fi
      if [ -z "$lanes" ] || [ "$width" -lt "$lanes" ]; then lanes=$width; fi
    fi
    dir=${dir%/*}
  done
  say "$gen $lanes"
}

# Une ligne par carte : nom|mémoire en Gio|génération|lignes
find_gpus() {
  smi=$(nvidia-smi --query-gpu=pci.bus_id,memory.total,pcie.link.gen.max,pcie.link.width.max,name --format=csv,noheader,nounits 2>/dev/null) || smi=''
  say "$smi" | while IFS=, read -r bus mem gen lanes name; do
    [ -n "$name" ] || continue
    mem=$(say "$mem" | awk '$1 ~ /^[0-9]+$/ { printf "%.2f", $1 / 1024 }')
    gen=$(say "$gen" | tr -cd '0-9') lanes=$(say "$lanes" | tr -cd '0-9')
    # 00000000:01:00.0 chez NVIDIA, 0000:01:00.0 dans le système
    dev=$SYS/bus/pci/devices/$(say "$bus" | tr 'A-F' 'a-f' | sed 's/^ *0000\([0-9a-f]\{4\}:\)/\1/; s/ //g')
    if [ -e "$dev" ]; then
      real=$(link "$(readlink -f "$dev")") g=${real% *} l=${real#* }
      if [ -n "$g" ] && { [ -z "$gen" ] || [ "$g" -lt "$gen" ]; }; then gen=$g; fi
      if [ -n "$l" ] && { [ -z "$lanes" ] || [ "$l" -lt "$lanes" ]; }; then lanes=$l; fi
    fi
    say "$(gpu_name "$name")|$mem|$gen|$lanes"
  done
  for dev in "$SYS"/bus/pci/devices/*; do
    [ -r "$dev/class" ] || continue
    case $(cat "$dev/class") in 0x03*) ;; *) continue ;; esac
    [ -e "$dev/physfn" ] && continue # carte virtuelle
    vendor=$(cat "$dev/vendor" 2>/dev/null) device=$(cat "$dev/device" 2>/dev/null) name=''
    case $vendor in
      0x10de) [ -n "$smi" ] && continue; maker=NVIDIA ;;
      0x1002) maker=AMD ;;
      0x8086) maker=Intel ;;
      *) continue ;; # cartes virtuelles et puces d'affichage de serveur
    esac
    # Nom exact d'une carte AMD, si le système a cette liste : il dépend aussi de la révision.
    if [ "$maker" = AMD ] && [ -r /usr/share/libdrm/amdgpu.ids ]; then
      name=$(awk -F ',[ \t]*' -v d="${device#0x}" -v r="$(sed 's/^0x//' "$dev/revision" 2>/dev/null)" 'toupper($1) == toupper(d) && toupper($2) == toupper(r) { print $3; exit }' /usr/share/libdrm/amdgpu.ids)
    fi
    if [ -z "$name" ]; then
      name=$(lspci -mm -s "${dev##*/}" 2>/dev/null | awk -F '"' 'NR == 1 { print $6 }')
      name="$maker ${name:-inconnue (${device#0x})}"
    fi
    mem=''
    [ -r "$dev/mem_info_vram_total" ] && mem=$(awk '$1 > 0 { printf "%.2f", $1 / 1073741824 }' "$dev/mem_info_vram_total" 2>/dev/null)
    real=$(link "$(readlink -f "$dev")")
    say "$(gpu_name "$name")|$mem|${real% *}|${real#* }"
  done
}

# nom|cœurs|GHz|processeurs|instructions
find_cpu() {
  base=''
  cpu0=$SYS/devices/system/cpu/cpu0
  if [ -r "$cpu0/cpufreq/base_frequency" ]; then base=$(awk '{ print $1 / 1000000 }' "$cpu0/cpufreq/base_frequency" 2>/dev/null)
  elif [ -r "$cpu0/acpi_cppc/nominal_freq" ]; then base=$(awk '$1 > 0 { print $1 / 1000 }' "$cpu0/acpi_cppc/nominal_freq" 2>/dev/null); fi
  top=''
  [ -r "$cpu0/cpufreq/cpuinfo_max_freq" ] && top=$(awk '{ print $1 / 1000000 }' "$cpu0/cpufreq/cpuinfo_max_freq" 2>/dev/null)
  awk -F '[ \t]*: ' -v base="$base" -v top="$top" '
    $1 == "model name" && name == "" { name = $2 }
    $1 == "physical id" { socket = $2; if (!(socket in seen)) { seen[socket] = 1; sockets++ } }
    $1 == "core id" && !((socket, $2) in core) { core[socket, $2] = 1; cores++ }
    $1 == "flags" && isa == "" { f = " " $2 " "; isa = f ~ / amx_tile / ? 1024 : f ~ / avx512f / ? 64 : f ~ / avx2 / ? 32 : f ~ / avx / ? 16 : "" }
    END {
      if (base == "" && match(name, /@ *[0-9.]+ *GHz/)) { base = substr(name, RSTART + 1, RLENGTH - 1); gsub(/[^0-9.]/, "", base) }
      if (base == "") base = top
      gsub(/[|]/, "", name); print name "|" cores "|" base "|" sockets "|" isa
    }' "$PROC/cpuinfo" 2>/dev/null
}

# capacité en Gio|MT/s|type|barrettes|emplacements|maximum en Gio|serveur
find_ram() {
  seen=$(awk '$1 == "MemTotal:" { printf "%.2f", $2 / 1048576 }' "$PROC/meminfo" 2>/dev/null)
  ecc=$(cat "$SYS"/devices/system/edac/mc/mc*/dimm*/dimm_mem_type 2>/dev/null | grep -m1 DDR)
  # Certains systèmes gardent une fiche des barrettes, lisible sans droits administrateur. On n'en prend que ces lignes.
  udevadm info --query=property --path=/devices/virtual/dmi/id 2>/dev/null |
    grep -E '^MEMORY_(ARRAY_(NUM_DEVICES|MAX_CAPACITY)|DEVICE_[0-9]+_(SIZE|TYPE|TYPE_DETAIL|CONFIGURED_SPEED_MTS))=' |
    awk -F= -v seen="$seen" -v ecc="$ecc" '
      /_SIZE=/ && $2 > 0 { sticks++; size += $2 }
      /_TYPE=/ && $2 ~ /^(LP)?DDR[345]$/ { type = $2 }
      /_TYPE_DETAIL=/ { if ($2 ~ /LRDIMM|Registered \(Buffered\)/) server = "true"; else if ($2 ~ /Unbuffered/ && server == "") server = "false" }
      /_CONFIGURED_SPEED_MTS=/ && $2 > 0 && (mts == "" || $2 + 0 < mts) { mts = $2 + 0 }
      /_NUM_DEVICES=/ { slots = $2 }
      /_MAX_CAPACITY=/ && $2 > 0 { max = sprintf("%.0f", $2 / 1073741824) }
      END {
        if (size) seen = sprintf("%.2f", size / 1073741824)
        if (type == "" && match(ecc, /DDR[345]/)) type = substr(ecc, RSTART, RLENGTH)
        if (server == "" && ecc != "") server = ecc ~ /Registered|Load-Reduced/ ? "true" : ecc ~ /Unbuffered/ ? "false" : ""
        print seen "|" mts "|" type "|" sticks "|" slots "|" max "|" server
      }'
}

# bus|génération|lignes
find_ssds() {
  for dev in "$SYS"/class/nvme/nvme*; do
    [ -e "$dev/device" ] || continue
    real=$(link "$(readlink -f "$dev/device")")
    say "nvme|${real% *}|${real#* }"
  done
  for dev in "$SYS"/block/sd*; do
    [ -r "$dev/queue/rotational" ] && [ "$(cat "$dev/queue/rotational")" = 0 ] || continue
    case $(readlink -f "$dev") in */usb*) ;; */ata*) say 'sata||' ;; *) say '||' ;; esac
  done
}

# Regroupe les lignes identiques, puis écrit une liste JSON. $1 : noms des champs.
to_json() {
  sort | uniq -c | awk -v keys="$1" '
    function value(x) { return x ~ /^[0-9]+([.][0-9]+)?$/ ? x + 0 : x == "true" || x == "false" ? x : x == "" ? "null" : "\"" x "\"" }
    BEGIN { n = split(keys, key, " "); printf "[" }
    { count = $1; sub(/^ *[0-9]+ /, ""); split($0, x, "|")
      printf "%s{\"n\":%d", (NR > 1 ? "," : ""), count
      for (i = 1; i <= n; i++) printf ",\"%s\":%s", key[i], value(x[i])
      printf "}" }
    END { printf "]" }'
}
# Un seul objet, sans compte.
one_json() { to_json "$1" | sed 's/^\[{"n":1,/{/; s/\]$//'; }

# Affiche en clair ce qui part dans le lien.
show() {
  case $2 in null) say "  $1 : illisible ici"; return ;; '[]') say "  $1 : rien trouvé"; return ;; esac
  say "$2" | awk -v title="$1" '
    BEGIN { split("mem=%s Go|gen=PCIe %s.0|lanes=x%s|cores=%s cœurs|ghz=%s GHz|sockets=%s processeur(s)|gib=%s Go|mts=%s MT/s|sticks=%s barrette(s)|slots=%s emplacements|max=%s Go au maximum", l, "|")
      for (i in l) { k = l[i]; sub(/=.*/, "", k); sub(/^[a-z]+=/, "", l[i]); label[k] = l[i] }
      isa[16] = "AVX"; isa[32] = "AVX2"; isa[64] = "AVX-512"; isa[1024] = "AMX" }
    { sub(/^\[/, ""); sub(/\]$/, ""); n = split($0, objects, /},[{]/)
      for (i = 1; i <= n; i++) { gsub(/^[{]|[}]$/, "", objects[i]); m = split(objects[i], pairs, /,"/); out = ""
        for (j = 1; j <= m; j++) { k = pairs[j]; sub(/^"/, "", k); v = k; sub(/":.*/, "", k); sub(/^[a-z]+":/, "", v); gsub(/"/, "", v)
          if (v == "null" || v == "false" || (k == "n" && v == 1)) continue
          if (k == "n") { out = v " x "; continue }
          if (k == "isa") v = isa[v]; else if (k == "server") v = "barrettes serveur"; else if (k == "bus") v = v == "nvme" ? "NVMe" : "SATA"; else if (k in label) { w = label[k]; sub(/%s/, v, w); v = w }
          out = out (out == "" || out ~ / x $/ ? "" : ", ") v }
        print "  " title " : " (out == "" ? "type inconnu" : out) } }'
}

main() {
  LC_ALL=C
  PATH=$PATH:/usr/sbin:/sbin:/usr/lib/wsl/lib
  export LC_ALL PATH
  if [ "$(uname -s)" != Linux ]; then say 'Ce programme marche seulement sous Linux. Sous Windows, prenez la commande Windows de la page.'; return 1; fi

  say '' 'Détection des composants de ce PC' ''
  say 'Ce programme va lire :'
  say '  - les cartes graphiques : nom, mémoire, liaison PCIe ;'
  say '  - le processeur : nom, cœurs, fréquence, instructions ;'
  say '  - la RAM : quantité, débit, barrettes, emplacements ;'
  say '  - les SSD : type et liaison PCIe ;'
  say '  - si c’est un PC portable ou non.'
  say 'Il ne lit rien d’autre : ni fichiers, ni nom, ni numéro de série, ni adresse.'
  say 'Rien n’est envoyé. Le résultat s’affiche ici, puis s’ouvre dans votre navigateur.' ''
  if ! (: </dev/tty) 2>/dev/null; then say 'Pas de clavier disponible pour demander votre accord : arrêt. Lancez la commande dans un terminal.'; return 1; fi
  printf 'Continuer ? [o/N] '
  answer=''
  IFS= read -r answer </dev/tty
  case $answer in o | O | oui | Oui | OUI | y | Y | yes) ;; *) say 'Arrêt. Rien n’a été lu.'; return 0 ;; esac

  wsl='' laptop=null gpus=null cpu=null ram=null ssds=null
  grep -qi microsoft "$PROC/version" 2>/dev/null && wsl=1

  list=$(find_gpus)
  if [ -n "$list" ]; then gpus=$(say "$list" | to_json 'name mem gen lanes')
  elif [ -z "$wsl" ] && [ -d "$SYS/bus/pci/devices" ]; then gpus='[]'; fi

  line=$(find_cpu | tidy)
  case $line in '' | '||||') ;; *) cpu=$(say "$line" | one_json 'name cores ghz sockets isa') ;; esac

  # WSL ne montre qu'une partie de la RAM, et pas les vrais disques.
  if [ -z "$wsl" ]; then
    line=$(find_ram)
    case $line in '' | '||||||') ;; *) ram=$(say "$line" | one_json 'gib mts type sticks slots max server') ;; esac
    list=$(find_ssds)
    if [ -n "$list" ]; then ssds=$(say "$list" | to_json 'bus gen lanes')
    elif cat "$SYS"/block/sd*/queue/rotational 2>/dev/null | grep -q 1; then ssds='[]'; fi
    case $(cat "$SYS/class/dmi/id/chassis_type" 2>/dev/null) in 8 | 9 | 10 | 14 | 30 | 31 | 32) laptop=true ;; 3 | 4 | 5 | 6 | 7 | 13 | 15 | 16 | 17 | 23 | 24 | 35) laptop=false ;; esac
  fi
  json="{\"v\":1,\"laptop\":$laptop,\"gpus\":$gpus,\"cpu\":$cpu,\"ram\":$ram,\"ssds\":$ssds}"

  say '' 'Trouvé :'
  show 'Carte graphique' "$gpus"
  show 'Processeur' "$cpu"
  show 'RAM' "$ram"
  show 'SSD' "$ssds"
  if [ -n "$wsl" ]; then say '' 'Vous êtes dans WSL : la RAM et les SSD ne sont pas lisibles ici. Lancez plutôt la commande Windows de la page.'
  else case $ram in null | *'"mts":null'* | *'"slots":null'*) say '' 'Linux ne donne pas tout sur la RAM sans droits administrateur (débit, emplacements…).' 'Vous compléterez ces champs dans la page.' ;; esac; fi

  code=$(printf '%s' "$json" | base64 2>/dev/null | tr -d '\n=' | tr '+/' '-_')
  if [ -z "$code" ]; then say '' "Ouvrez $PAGE et collez-y ce texte :" '' "$json" ''; return 0; fi
  url="$PAGE#pc=$code"
  opener=''
  if [ -n "$wsl" ]; then command -v wslview >/dev/null 2>&1 && opener=wslview
  elif [ -n "$DISPLAY$WAYLAND_DISPLAY" ] && command -v xdg-open >/dev/null 2>&1; then opener=xdg-open; fi
  if [ -n "$opener" ]; then
    say '' 'La page s’ouvre dans votre navigateur. Sinon, ouvrez ce lien, ou collez-le dans la page :'
    "$opener" "$url" >/dev/null 2>&1 &
  else say '' 'Ouvrez ce lien dans votre navigateur, ou collez-le dans la page :'; fi
  say '' "$url" ''
}

# Tout est défini avant ce point : un téléchargement coupé ne lance rien.
main </dev/null
