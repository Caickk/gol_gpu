#!/usr/bin/env bash
###############################################################################
# run_all.sh - TEC508/PGCC011 - Programação para GPU (OpenCL)
# Game of Life: serial (gol.c) e OpenCL (gol_opencl.c + gol_kernel.cl)
# Script único para três ambientes (detecção automática, sem flags):
#   NVIDIA (referência do enunciado)  |  AMD Radeon (Mesa Rusticl + amdgpu)
#   Intel Iris/UHD Xe-LP (NEO + i915/xe)
#
# Uso:  ./run_all.sh [ETAPA ...]        (sem argumentos = all)
#       ./run_all.sh 3.2.3              só /usr/bin/time (seção 3.2.3)
#       ./run_all.sh env monitor tables atualiza ambiente, monitor e tabelas
#       ./run_all.sh help               mostra este cabeçalho (etapas e aliases)
#
# ETAPAS (ordem do roteiro do enunciado; aliases = nº da seção ou do passo rN):
#   env       r2        clinfo, /etc/OpenCL/vendors, lscpu, amdgpu/intel/nvidia (seção 8 / 3.8)
#   build     r3 3.1.2  compila serial e OpenCL (3.1)
#   serial    r1 3.1.1  baseline serial, /usr/bin/time -v (3.1.1)
#   valid     r4        corretude OpenCL x serial, grade inteira (3.1.2)
#   measure   r5 3.2.1 3.2.2   T_kernel por eventos + T_total no host (3.2.1/3.2.2)
#   time      3.2.3     /usr/bin/time -v sobre o programa OpenCL (3.2.3)
#   localsize r6 3.3    local size 32..512, REPS execuções cada (3.3)
#   occupancy r7 3.4    clGetDeviceInfo + ocupação teórica (3.4)
#   opt       r8 3.5    variantes de kernel (otimizações), se existirem (3.5)
#   metrics   r9 3.6    bandwidth, GIOPS, speedup (3.6) - só tabelas, usa dados
#                       de serial/measure/localsize
#   compare   r10 3.7   varredura de N (crossover) + tabela comparativa (3.7)
#   monitor   r11 3.8   monitoramento: amdgpu sysfs | intel sysfs+fdinfo+RAPL | nvidia-smi dmon (3.8)
#   tables              regera todas as tabelas e o README.md
#   all                 tudo, na ordem acima
###############################################################################
set -uo pipefail

# Ativa driver Mesa Rusticl (radeonsi) apenas se houver GPU AMD (vendor 0x1002) e a
# variável não tiver sido definida; em Intel/NVIDIA nada é exportado.
RUSTICL_ENABLE="${RUSTICL_ENABLE:-}"
if [[ -z $RUSTICL_ENABLE ]]; then
  for _v in /sys/class/drm/card[0-9]*/device/vendor; do
    [[ -r $_v && "$(cat "$_v" 2>/dev/null)" == 0x1002 ]] && { RUSTICL_ENABLE=radeonsi; break; }
  done
fi
[[ -n $RUSTICL_ENABLE ]] && export RUSTICL_ENABLE

#============================ CONFIGURAÇÃO ====================================
SRC_DIR="${SRC_DIR:-$PWD}"
pick() { for f in "$@"; do [[ -f $f ]] && { readlink -f "$f"; return; }; done; readlink -m "$1"; }
SERIAL_SRC="${SERIAL_SRC:-$(pick "$SRC_DIR/gol.c" "$SRC_DIR/programa_serial.c" "$SRC_DIR/gol_serial.c")}"
OCL_SRC="${OCL_SRC:-$(pick "$SRC_DIR/gol_opencl.c" "$SRC_DIR/programa_opencl.c")}"
KERNEL_SRC="${KERNEL_SRC:-$(pick "$SRC_DIR/gol_kernel.cl" "$SRC_DIR/kernel.cl")}"

W="${W:-500}"; H="${H:-500}"; ITER="${ITER:-50000}"   # problema base (iter <= ITER => ITER+1 gerações)
REPS="${REPS:-3}"                      # repetições (>=3 pelo enunciado) p/ measure, time, localsize, opt, sweep
SERIAL_REPS="${SERIAL_REPS:-1}"        # baseline serial (>=200 s): 1 execução
LOCAL_LIST="${LOCAL_LIST:-32 64 128 256 512}"
LOCAL_DEFAULT="${LOCAL_DEFAULT:-256}"  # local size de measure/time/opt/monitor/sweep
VAL_CASES="${VAL_CASES:-64x64x100 50x37x200 7x5x51 500x500x300}"   # wxhxiter
SWEEP_SIZES="${SWEEP_SIZES:-32 64 128 256 512 1024 2048 4096}"     # grades NxN (crossover)
SWEEP_ITER="${SWEEP_ITER:-100}"
SWEEP_REPS="${SWEEP_REPS:-$REPS}"
MON_ITER="${MON_ITER:-$ITER}"; MON_REPEAT="${MON_REPEAT:-3}"; MON_INTERVAL="${MON_INTERVAL:-1}"
NVSMI_ID="${NVSMI_ID:-0}"              # índice da GPU no nvidia-smi (se NVIDIA)
RUN_TIMEOUT="${RUN_TIMEOUT:-7200}"
CC="${CC:-gcc}"; CFLAGS="${CFLAGS:--O2 -g}"
OCL_CFLAGS="${OCL_CFLAGS:-}"           # ex.: -I/opt/opencl/include
OCL_LIBS="${OCL_LIBS:--lOpenCL}"       # vai DEPOIS do fonte (ld --as-needed)
OPS_PER_CELL="${OPS_PER_CELL:-70}"     # modelo de contagem de operações inteiras (ver README)
PEAK_BW_GBS="${PEAK_BW_GBS:-}"         # vazio: 44.0 Radeon 610M | 672 TITAN RTX | Intel: estimado via dmidecode, senão n/d
PEAK_GOPS="${PEAK_GOPS:-}"             # vazio: 486.4 Radeon 610M | 16300 TITAN RTX | Intel Xe-LP: EUs x 16 x clock máx. | senão n/d
GPU_MAX_MHZ="${GPU_MAX_MHZ:-}"         # Intel: clock máx. da GPU (MHz) p/ o pico FP32; vazio = sysfs (RP0) ou clinfo
MAX_THREADS_PER_CU="${MAX_THREADS_PER_CU:-}"; MAX_WG_PER_CU="${MAX_WG_PER_CU:-}"
REGS_PER_CU="${REGS_PER_CU:-}"; LOCAL_MEM_PER_CU="${LOCAL_MEM_PER_CU:-}"
WARP_SIZE="${WARP_SIZE:-}"; KERNEL_REGS="${KERNEL_REGS:-}"; KERNEL_LOCAL_BYTES="${KERNEL_LOCAL_BYTES:-0}"
OPT_VARIANTS="${OPT_VARIANTS:-baseline=$KERNEL_SRC coalescencia=$SRC_DIR/gol_kernel_coalesc.cl local=$SRC_DIR/gol_kernel_local.cl constant=$SRC_DIR/gol_kernel_constant.cl}"
PREV_CONF="${PREV_CONF:-$SRC_DIR/dados_anteriores.conf}"

OUT="${OUT:-$PWD/resultados}"
BIN="$OUT/bin"; TAB="$OUT/tabelas"; CSV="$OUT/csv"
D_ENV="$OUT/00_ambiente"; D_BUILD="$OUT/01_build"; D_SER="$OUT/02_serial"; D_VAL="$OUT/03_validacao"
D_MEAS="$OUT/04_medicao"; D_TIME="$OUT/05_time"; D_LS="$OUT/06_localsize"; D_OCC="$OUT/07_ocupacao"
D_OPT="$OUT/08_otimizacoes"; D_CMP="$OUT/10_comparacao"; D_MON="$OUT/11_monitoramento"
SERIAL_BIN="$BIN/programa_serial"; OCL_BIN="$BIN/programa_opencl"
LOG="$OUT/comandos_executados.log"
export GOL_KERNEL="$KERNEL_SRC"        # lido pelo host OpenCL

#============================ ETAPAS E ALIASES ================================
ORDER=(env build serial valid measure time localsize occupancy opt metrics compare monitor tables)
canon() { case "$1" in
  all) echo all;;
  env|r2) echo env;;
  build|r3|3.1.2) echo build;;
  serial|r1|3.1.1) echo serial;;
  3.1) echo "build serial valid";;
  valid|r4) echo valid;;
  measure|r5|3.2.1|3.2.2) echo measure;;
  3.2) echo "measure time";;
  time|3.2.3) echo time;;
  localsize|r6|3.3) echo localsize;;
  occupancy|r7|3.4) echo occupancy;;
  opt|r8|3.5) echo opt;;
  metrics|r9|3.6|3.6.1|3.6.2|3.6.3) echo metrics;;
  compare|r10|3.7) echo compare;;
  monitor|r11) echo monitor;;
  3.8) echo "env monitor";;
  tables) echo tables;;
  help|-h|--help) echo help;;
  *) echo "?$1";;
esac; }
STEPS=()
for a in "$@"; do for s in $(canon "$a"); do STEPS+=("$s"); done; done
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(all)
for s in "${STEPS[@]}"; do
  if [[ $s == help ]]; then sed -n '2,/^###*$/p' "$0" | sed 's/^# \{0,1\}//' | head -45; exit 0; fi
  [[ $s == \?* ]] && { echo "Etapa desconhecida: ${s#?} (use ./run_all.sh help)" >&2; exit 1; }
done
want() { [[ " ${STEPS[*]} " == *" all "* || " ${STEPS[*]} " == *" $1 "* ]]; }

mkdir -p "$BIN" "$TAB" "$CSV" "$D_ENV" "$D_BUILD" "$D_SER" "$D_VAL" "$D_MEAS" "$D_TIME" "$D_LS" "$D_OCC" "$D_OPT" "$D_CMP" "$D_MON"
log() { echo "[$(date +%F' '%T)] $*" | tee -a "$LOG"; }

# parâmetros desta execução (lidos pelo analyze.py); "tables" sozinho preserva os anteriores
if ! { [[ ${#STEPS[@]} -eq 1 && ${STEPS[0]} == tables ]] && [[ -f "$OUT/parametros.txt" ]]; }; then
  { for v in W H ITER REPS SERIAL_REPS LOCAL_LIST LOCAL_DEFAULT VAL_CASES SWEEP_SIZES SWEEP_ITER SWEEP_REPS \
             MON_ITER MON_REPEAT MON_INTERVAL OPS_PER_CELL PEAK_BW_GBS PEAK_GOPS MAX_THREADS_PER_CU MAX_WG_PER_CU \
             REGS_PER_CU LOCAL_MEM_PER_CU WARP_SIZE KERNEL_REGS GPU_MAX_MHZ KERNEL_LOCAL_BYTES OPT_VARIANTS PREV_CONF \
             SERIAL_SRC OCL_SRC KERNEL_SRC RUSTICL_ENABLE; do printf '%s="%s"\n' "$v" "${!v}"; done; } > "$OUT/parametros.txt"
fi
if [[ ! -f "$PREV_CONF" ]]; then
  cat > "$PREV_CONF" <<'EOF'
# Resultados dos trabalhos anteriores (tabela comparativa 3.7). Preencha em segundos
# (wall-clock) e rode ./run_all.sh compare (ou tables). Vazio = placeholder na tabela.
OPENMP_WALL_S=
OPENMP_NOTE=
MPI_WALL_S=
MPI_NOTE=
EOF
fi

#=========================== FUNÇÕES AUXILIARES ===============================
need_time() { [[ -x /usr/bin/time ]] || { echo "ERRO: /usr/bin/time não existe (instale o pacote 'time')." >&2; exit 1; }; }

# Helpers de telemetria AMD via sysfs (/sys/class/drm/card*/device)
find_amd_drm() {
  for d in /sys/class/drm/card[0-9]*/device; do
    [[ -f "$d/vendor" ]] && [[ "$(cat "$d/vendor" 2>/dev/null)" == "0x1002" ]] && { echo "$d"; return 0; }
  done
  return 1
}
amd_max_sclk() {
  local dev=$1
  if [[ -r "$dev/pp_dpm_sclk" ]]; then
    awk '{gsub(/[^0-9]/,"",$2); if($2+0>m) m=$2+0} END {if(m>0) print m}' "$dev/pp_dpm_sclk" 2>/dev/null
  fi
}
amd_snapshot() {
  local dev=$1 hw
  hw=$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n1 || true)
  echo "DRM_DEVICE=$dev"
  [[ -r "$dev/gpu_busy_percent" ]] && echo "gpu_busy_percent=$(cat "$dev/gpu_busy_percent" 2>/dev/null)"
  [[ -r "$dev/mem_info_vram_used" ]] && echo "vram_used_bytes=$(cat "$dev/mem_info_vram_used" 2>/dev/null)"
  [[ -r "$dev/mem_info_vram_total" ]] && echo "vram_total_bytes=$(cat "$dev/mem_info_vram_total" 2>/dev/null)"
  [[ -r "$dev/mem_info_gtt_used" ]] && echo "gtt_used_bytes=$(cat "$dev/mem_info_gtt_used" 2>/dev/null)"
  [[ -r "$dev/mem_info_gtt_total" ]] && echo "gtt_total_bytes=$(cat "$dev/mem_info_gtt_total" 2>/dev/null)"
  if [[ -r "$dev/pp_dpm_sclk" ]]; then echo "--- pp_dpm_sclk ---"; cat "$dev/pp_dpm_sclk" 2>/dev/null; fi
  if [[ -r "$dev/pp_dpm_mclk" ]]; then echo "--- pp_dpm_mclk ---"; cat "$dev/pp_dpm_mclk" 2>/dev/null; fi
  if [[ -n "$hw" ]]; then
    for f in temp1_input power1_average power1_input freq1_input; do
      [[ -r "$hw/$f" ]] && echo "$f=$(cat "$hw/$f" 2>/dev/null)"
    done
  fi
}
amd_sample_line() {
  local dev=$1 hw sm="-" pwr="-" pclk="-" mclk="-" gtemp="-" vram="-" gtt="-" raw
  hw=$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n1 || true)
  [[ -r "$dev/gpu_busy_percent" ]] && sm=$(cat "$dev/gpu_busy_percent" 2>/dev/null || echo "-")
  if [[ -r "$dev/pp_dpm_sclk" ]]; then
    raw=$(awk '/\*/ {gsub(/[^0-9]/,"",$2); print $2; exit}' "$dev/pp_dpm_sclk" 2>/dev/null || true)
    [[ -n "$raw" ]] && pclk="$raw"
  elif [[ -n "$hw" && -r "$hw/freq1_input" ]]; then
    raw=$(cat "$hw/freq1_input" 2>/dev/null || true)
    [[ -n "$raw" ]] && pclk=$(awk -v v="$raw" 'BEGIN{printf "%.0f", v/1000000}')
  fi
  if [[ -r "$dev/pp_dpm_mclk" ]]; then
    raw=$(awk '/\*/ {gsub(/[^0-9]/,"",$2); print $2; exit}' "$dev/pp_dpm_mclk" 2>/dev/null || true)
    [[ -n "$raw" ]] && mclk="$raw"
  fi
  if [[ -n "$hw" && -r "$hw/temp1_input" ]]; then
    raw=$(cat "$hw/temp1_input" 2>/dev/null || true)
    [[ -n "$raw" ]] && gtemp=$(awk -v v="$raw" 'BEGIN{printf "%.1f", v/1000}')
  fi
  if [[ -n "$hw" ]]; then
    if [[ -r "$hw/power1_average" ]]; then raw=$(cat "$hw/power1_average" 2>/dev/null || true)
    elif [[ -r "$hw/power1_input" ]]; then raw=$(cat "$hw/power1_input" 2>/dev/null || true)
    else raw=""; fi
    [[ -n "$raw" ]] && pwr=$(awk -v v="$raw" 'BEGIN{printf "%.2f", v/1000000}')
  fi
  if [[ -r "$dev/mem_info_vram_used" ]]; then
    raw=$(cat "$dev/mem_info_vram_used" 2>/dev/null || true)
    [[ -n "$raw" ]] && vram=$(awk -v v="$raw" 'BEGIN{printf "%.1f", v/1048576}')
  fi
  if [[ -r "$dev/mem_info_gtt_used" ]]; then
    raw=$(cat "$dev/mem_info_gtt_used" 2>/dev/null || true)
    [[ -n "$raw" ]] && gtt=$(awk -v v="$raw" 'BEGIN{printf "%.1f", v/1048576}')
  fi
  printf '%s %s %s %s %s %s %s %s\n' "$(date +%s)" "${sm:-"-"}" "$pwr" "$pclk" "$mclk" "$gtemp" "$vram" "$gtt"
}

# Helpers de telemetria Intel (i915 e xe): sysfs (frequência), fdinfo DRM (utilização do
# processo), RAPL (energia) e temperatura do pacote. Tudo opcional: o que não existir vira "-".
find_intel_drm() {
  for d in /sys/class/drm/card[0-9]*/device; do
    [[ -f "$d/vendor" ]] && [[ "$(cat "$d/vendor" 2>/dev/null)" == "0x8086" ]] && { echo "$d"; return 0; }
  done
  return 1
}
intel_driver() { basename "$(readlink -f "$1/driver" 2>/dev/null)" 2>/dev/null; }   # i915 | xe
# intel_read_freq act|cur|max DEV -> MHz (i915 legado, i915 novo gt/gt0, xe freq0)
intel_read_freq() {
  local kind=$1 dev=$2 card f cands
  card="${dev%/device}"
  case $kind in
    act) cands="$card/gt_act_freq_mhz $card/gt/gt0/rps_act_freq_mhz $dev/tile0/gt0/freq0/act_freq";;
    cur) cands="$card/gt_cur_freq_mhz $card/gt/gt0/rps_cur_freq_mhz $dev/tile0/gt0/freq0/cur_freq";;
    max) cands="$card/gt_RP0_freq_mhz $card/gt/gt0/rps_RP0_freq_mhz $dev/tile0/gt0/freq0/rp0_freq $card/gt_max_freq_mhz $card/gt/gt0/rps_max_freq_mhz $dev/tile0/gt0/freq0/max_freq";;
    *) return 1;;
  esac
  for f in $cands; do [[ -r $f ]] && { cat "$f" 2>/dev/null; return 0; }; done
  return 1
}
# intel_rapl_uj pkg|gfx -> energia acumulada (uJ) ou "-" (energy_uj costuma exigir root)
intel_rapl_uj() {
  local d nm v
  for d in /sys/class/powercap/intel-rapl:[0-9]*; do
    [[ -r $d/name ]] || continue; nm=$(cat "$d/name" 2>/dev/null)
    if { [[ $1 == pkg ]] && [[ $nm == package-* ]]; } || { [[ $1 == gfx ]] && [[ $nm == uncore ]]; }; then
      v=$(cat "$d/energy_uj" 2>/dev/null); [[ -n $v ]] && { echo "$v"; return 0; }
    fi
  done
  echo "-"
}
intel_pkg_temp() {   # miligraus do pacote (CPU+iGPU compartilham o die)
  local z
  for z in /sys/class/thermal/thermal_zone*; do
    [[ "$(cat "$z/type" 2>/dev/null)" == x86_pkg_temp ]] && { cat "$z/temp" 2>/dev/null; return 0; }
  done
  return 1
}
# intel_fdinfo_sample PID [DIR] -> "eng_ns cyc_busy cyc_tot mem_mib" somados nos clientes DRM i915/xe
# do processo (sem dupla contagem por drm-client-id). i915: drm-engine-render/compute (ns);
# xe: drm-cycles-/drm-total-cycles- de rcs/ccs (engine mais ocupado). Sem dados: "- - - -".
intel_fdinfo_sample() {
  local dir="${2:-/proc/$1/fdinfo}"
  [[ -d $dir ]] || { echo "- - - -"; return 0; }
  awk '
    function flush(  e) { if (drm && !(cid in seen)) { seen[cid]=1; ns+=fns; mem+=fmem; any=1
        for (e in fcyc) cyc[e]+=fcyc[e]; for (e in ftot) tot[e]+=ftot[e] } }
    FNR==1 { if (NR>1) flush(); drm=0; cid=FILENAME; fns=0; fmem=0; delete fcyc; delete ftot }
    $1=="drm-driver:" { drm=($2=="i915" || $2=="xe") }
    $1=="drm-client-id:" { cid=pdev "/" $2 }
    $1=="drm-pdev:" { pdev=$2 }
    $1 ~ /^drm-engine-(render|compute):$/ { fns+=$2 }
    $1 ~ /^drm-cycles-(rcs|ccs):$/ { e=$1; sub(/^drm-cycles-/,"",e); sub(/:$/,"",e); fcyc[e]+=$2 }
    $1 ~ /^drm-total-cycles-(rcs|ccs):$/ { e=$1; sub(/^drm-total-cycles-/,"",e); sub(/:$/,"",e); ftot[e]+=$2 }
    $1 ~ /^drm-total-system[0-9]*:$/ { v=$2; u=$3; if (u=="KiB") v/=1024; else if (u=="GiB") v*=1024; else if (u!="MiB") v/=1048576; fmem+=v }
    END { if (NR>0) flush()
      if (!any) { print "- - - -"; exit }
      best=""; for (e in cyc) if (best=="" || cyc[e]>cyc[best]) best=e
      printf "%s %s %s %.1f\n", (ns>0?ns:"-"), (best!=""?cyc[best]:"-"), (best!=""?tot[best]:"-"), mem }
  ' "$dir"/* 2>/dev/null || echo "- - - -"
}
intel_snapshot() {   # DEV [PID]
  local dev=$1 k v
  echo "DRM_DEVICE=$dev"; echo "driver=$(intel_driver "$dev")"; echo "kernel=$(uname -r)"
  [[ -r $dev/device ]] && echo "pci_device=$(cat "$dev/device" 2>/dev/null)"
  for k in act cur max; do v=$(intel_read_freq $k "$dev") && echo "freq_${k}_mhz=$v"; done
  echo "rapl_pkg_uj=$(intel_rapl_uj pkg)"; echo "rapl_gfx_uj=$(intel_rapl_uj gfx)"
  echo "pkg_temp_mC=$(intel_pkg_temp || echo -)"
  [[ -n ${2:-} ]] && { echo "--- fdinfo (eng_ns cyc_busy cyc_tot mem_mib) ---"; intel_fdinfo_sample "$2"; }
  return 0
}
# linha de amostra: ts_ns eng_ns cyc_busy cyc_tot mem_mib freq_act freq_cur pkg_uj gfx_uj ptemp_mC
intel_sample_line() {   # DEV [PID]
  local dev=$1 pid=${2:-} fd="- - - -" fa fc
  [[ -n $pid ]] && fd=$(intel_fdinfo_sample "$pid")
  fa=$(intel_read_freq act "$dev" || true); fc=$(intel_read_freq cur "$dev" || true)
  printf '%s %s %s %s %s %s %s\n' "$(date +%s%N)" "$fd" "${fa:--}" "${fc:--}" "$(intel_rapl_uj pkg)" "$(intel_rapl_uj gfx)" "$(intel_pkg_temp || echo -)"
}
# memória física (dmidecode) para estimar o pico de BW; precisa de root. Um arquivo
# colocado manualmente em 00_ambiente/dmidecode_mem.txt é preservado e usado.
intel_memory_probe() {
  local out="$D_ENV/dmidecode_mem.txt"
  if [[ -s $out ]] && grep -q 'Memory Device' "$out" 2>/dev/null; then log "dmidecode_mem.txt já existe (mantido)"; return 0; fi
  if command -v dmidecode >/dev/null 2>&1; then
    dmidecode -t memory > "$out" 2>/dev/null
    grep -q 'Memory Device' "$out" 2>/dev/null || sudo -n dmidecode -t memory > "$out" 2>/dev/null
  fi
  if ! grep -q 'Memory Device' "$out" 2>/dev/null; then
    echo "dmidecode indisponível sem root. Gere manualmente: sudo dmidecode -t memory > $out" > "$out"
    log "AVISO: sem dmidecode/root; pico de BW Intel ficará n/d (defina PEAK_BW_GBS ou rode: sudo dmidecode -t memory > $out e depois ./run_all.sh tables)."
  fi
}

do_build() {
  log "### build"
  [[ -f "$SERIAL_SRC" && -f "$OCL_SRC" && -f "$KERNEL_SRC" ]] || { log "ERRO: fonte não encontrado (SERIAL_SRC=$SERIAL_SRC OCL_SRC=$OCL_SRC KERNEL_SRC=$KERNEL_SRC)"; exit 1; }
  local c1="$CC $CFLAGS -o $SERIAL_BIN $SERIAL_SRC"
  local c2="$CC $CFLAGS $OCL_CFLAGS -o $OCL_BIN $OCL_SRC $OCL_LIBS"
  echo "$c1" > "$D_BUILD/serial.cmd"; echo "$c2" > "$D_BUILD/opencl.cmd"
  log "$c1"; $c1 > "$D_BUILD/serial.log" 2>&1; echo $? > "$D_BUILD/serial.rc"
  log "$c2"; $c2 > "$D_BUILD/opencl.log" 2>&1; echo $? > "$D_BUILD/opencl.rc"
  if [[ $(cat "$D_BUILD/serial.rc") != 0 || $(cat "$D_BUILD/opencl.rc") != 0 ]]; then
    log "ERRO de compilação (veja $D_BUILD/*.log). Dica: instale ocl-icd-opencl-dev (header CL/cl.h) ou use OCL_CFLAGS/OCL_LIBS."
    return 1
  fi
}
ensure_bins() {
  if [[ ! -x $SERIAL_BIN || ! -x $OCL_BIN || $SERIAL_SRC -nt $SERIAL_BIN || $OCL_SRC -nt $OCL_BIN ]]; then
    do_build || exit 1
  fi
}

# preflight: 1 execução mínima; se o ambiente OpenCL estiver quebrado, aborta em vez de repetir falhas
PREFLIGHT_DONE=0
preflight() {
  [[ $PREFLIGHT_DONE == 1 || ${SKIP_PREFLIGHT:-0} == 1 ]] && return 0
  mkdir -p "$D_ENV"; log "preflight: teste mínimo do ambiente OpenCL (RUSTICL_ENABLE=$RUSTICL_ENABLE)"
  "$OCL_BIN" 32 32 0 32 < /dev/null > "$D_ENV/preflight.out" 2> "$D_ENV/preflight.err"; local rc=$?
  if (( rc != 0 )); then
    log "ERRO: o programa OpenCL falhou no teste mínimo (rc=$rc). Nenhuma etapa que usa OpenCL foi executada."
    sed 's/^/  | /' "$D_ENV/preflight.err" | tee -a "$LOG"
    { echo "  /etc/OpenCL/vendors:"; ls -la /etc/OpenCL/vendors/ 2>&1 | sed 's/^/    /'; } | tee -a "$LOG"
    log "Rode './run_all.sh env' e veja $D_ENV/{clinfo,vendors,amdgpu_info,intel_info}.txt. Para ignorar este teste: SKIP_PREFLIGHT=1."
    exit 3
  fi
  PREFLIGHT_DONE=1
}
ensure_ocl() { ensure_bins; preflight; }

# ocl_run BASE w h iter local [dump]  (TIMED=1 => /usr/bin/time -v). Gera BASE.out/.err/.rc[/.time]
ocl_run() {
  local base=$1 rc; shift
  log "RUN opencl: $* -> ${base#$OUT/}"
  if [[ ${TIMED:-0} == 1 ]]; then
    /usr/bin/time -v -o "$base.time" timeout "$RUN_TIMEOUT" "$OCL_BIN" "$@" < /dev/null > "$base.out" 2> "$base.err"; rc=$?
  else
    timeout "$RUN_TIMEOUT" "$OCL_BIN" "$@" < /dev/null > "$base.out" 2> "$base.err"; rc=$?
  fi
  echo "$rc" > "$base.rc"
  case $rc in 0) ;; 2) log "  local size inválido para o dispositivo (rc=2)";; *) log "  AVISO: retorno $rc (veja ${base#$OUT/}.err)";; esac
  return 0
}
# serial_run BASE w h iter [dump]  (TIMED=1 => time -v)
serial_run() {
  local base=$1 rc; shift
  log "RUN serial: $* -> ${base#$OUT/}"
  if [[ ${TIMED:-0} == 1 ]]; then
    /usr/bin/time -v -o "$base.time" timeout "$RUN_TIMEOUT" "$SERIAL_BIN" "$@" < /dev/null > "$base.out" 2> "$base.err"; rc=$?
  else
    timeout "$RUN_TIMEOUT" "$SERIAL_BIN" "$@" < /dev/null > "$base.out" 2> "$base.err"; rc=$?
  fi
  echo "$rc" > "$base.rc"; (( rc != 0 )) && log "  AVISO: retorno $rc (veja ${base#$OUT/}.err)"
  return 0
}

OCL_COMM="$(basename "$OCL_BIN" | cut -c1-15)"      # nome (comm) do processo, p/ pgrep -x
dev_vendor() {   # fabricante do dispositivo OpenCL usado (lido da saída do host)
  local f v
  for f in "$D_ENV/preflight.out" "$D_ENV/devinfo_host.out" "$D_OCC/devinfo.out" "$D_MEAS/run_r1.out"; do
    [[ -f $f ]] || continue
    v=$(sed -n 's/^Vendor *: *//p' "$f" | head -n1); [[ -n $v ]] && { echo "$v"; return 0; }
  done
  return 0
}

ANALYZE=()

#================================ ETAPAS ======================================
# ---- env: ambiente (seção 8, roteiro 2) --------------------------------------
if want env; then
  log "### env"; ensure_bins
  { ls -la /etc/OpenCL/vendors/ 2>&1; for f in /etc/OpenCL/vendors/*.icd; do [[ -f $f ]] && echo "$f: $(cat "$f")"; done; } > "$D_ENV/vendors.txt" 2>&1
  if command -v clinfo >/dev/null 2>&1; then clinfo > "$D_ENV/clinfo.txt" 2>&1; else echo "clinfo não encontrado" > "$D_ENV/clinfo.txt"; log "AVISO: clinfo não instalado."; fi
  { LC_ALL=C lscpu; } > "$D_ENV/lscpu.txt" 2>&1     # LC_ALL=C: rótulos em inglês (o parser não lê pt_BR)
  { uname -a; grep PRETTY_NAME /etc/os-release; $CC --version | head -1; free -h; } > "$D_ENV/sistema.txt" 2>&1
  { ls -l /usr/include/CL/cl.h 2>&1; ls -l /usr/lib/x86_64-linux-gnu/libOpenCL.so* 2>&1; } > "$D_ENV/opencl_dev.txt" 2>&1
  AMD_DEV="$(find_amd_drm || true)"
  if [[ -n "$AMD_DEV" ]]; then
    { lspci | grep -i -E 'vga|3d|display' 2>&1; amd_snapshot "$AMD_DEV"; } > "$D_ENV/amdgpu_info.txt" 2>&1
  else
    echo "dispositivo amdgpu não encontrado em /sys/class/drm" > "$D_ENV/amdgpu_info.txt"
  fi
  INTEL_DEV="$(find_intel_drm || true)"
  if [[ -n "$INTEL_DEV" ]]; then
    { lspci | grep -i -E 'vga|3d|display' 2>&1; intel_snapshot "$INTEL_DEV"; } > "$D_ENV/intel_info.txt" 2>&1
    intel_memory_probe
  else
    echo "dispositivo Intel não encontrado em /sys/class/drm" > "$D_ENV/intel_info.txt"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi > "$D_ENV/nvidia-smi.txt" 2>&1; nvidia-smi -q > "$D_ENV/nvidia-smi-q.txt" 2>&1
  else echo "nvidia-smi não encontrado (dispositivo não-NVIDIA ou driver ausente)" > "$D_ENV/nvidia-smi.txt"; fi
  ocl_run "$D_ENV/devinfo_host" 32 32 0 32     # limites reais via clGetDeviceInfo (programa host)
  ANALYZE+=(env)
fi

# ---- build (3.1) ---------------------------------------------------------------
if want build; then do_build || exit 1; ANALYZE+=(build); fi

# ---- serial (3.1.1, roteiro 1) ---------------------------------------------------
if want serial; then
  need_time; ensure_bins
  log "### serial: ${W}x${H}, iter=$ITER (SERIAL_REPS=$SERIAL_REPS)"
  for i in $(seq 1 "$SERIAL_REPS"); do TIMED=1 serial_run "$D_SER/serial_r$i" "$W" "$H" "$ITER"; done
  ANALYZE+=(serial)
fi

# ---- valid (3.1.2, roteiro 4): grade inteira, serial x OpenCL --------------------
if want valid; then
  log "### valid: casos {$VAL_CASES} x local {$LOCAL_LIST}"; ensure_ocl
  for c in $VAL_CASES; do
    IFS=x read -r vw vh vi <<< "$c"
    sb="$D_VAL/serial_$c"; serial_run "$sb" "$vw" "$vh" "$vi" "$sb.dump"
    for L in $LOCAL_LIST; do
      ob="$D_VAL/ocl_${c}_L$L"; ocl_run "$ob" "$vw" "$vh" "$vi" "$L" "$ob.dump"
      if [[ $(cat "$ob.rc") == 0 && -f "$sb.dump" && -f "$ob.dump" ]]; then
        if cmp -s "$sb.dump" "$ob.dump"; then echo PASS > "$ob.cmp"; else echo FAIL > "$ob.cmp"; fi
      else echo NA > "$ob.cmp"; fi
    done
  done
  ANALYZE+=(valid)
fi

# ---- measure (3.2.1 / 3.2.2, roteiro 5): eventos + T_total no host -----------------
if want measure; then
  log "### measure: ${W}x${H} iter=$ITER local=$LOCAL_DEFAULT REPS=$REPS"; ensure_ocl
  for i in $(seq 1 "$REPS"); do ocl_run "$D_MEAS/run_r$i" "$W" "$H" "$ITER" "$LOCAL_DEFAULT"; done
  ANALYZE+=(measure)
fi

# ---- time (3.2.3): /usr/bin/time -v sobre o programa OpenCL -------------------------
if want time; then
  need_time; ensure_ocl
  log "### time (3.2.3): ${W}x${H} iter=$ITER local=$LOCAL_DEFAULT REPS=$REPS"
  for i in $(seq 1 "$REPS"); do TIMED=1 ocl_run "$D_TIME/run_r$i" "$W" "$H" "$ITER" "$LOCAL_DEFAULT"; done
  ANALYZE+=(time)
fi

# ---- localsize (3.3, roteiro 6) -------------------------------------------------------
if want localsize; then
  log "### localsize: {$LOCAL_LIST} x REPS=$REPS (${W}x${H}, iter=$ITER)"; ensure_ocl
  for L in $LOCAL_LIST; do
    for i in $(seq 1 "$REPS"); do
      ocl_run "$D_LS/L${L}_r$i" "$W" "$H" "$ITER" "$L"
      [[ $(cat "$D_LS/L${L}_r$i.rc") == 2 ]] && break      # inválido: não repete
    done
  done
  ANALYZE+=(localsize)
fi

# ---- occupancy (3.4, roteiro 7): limites reais do dispositivo -------------------------
if want occupancy; then
  log "### occupancy"; ensure_ocl
  ocl_run "$D_OCC/devinfo" 32 32 0 32
  command -v clinfo >/dev/null 2>&1 && clinfo > "$D_OCC/clinfo.txt" 2>&1
  ANALYZE+=(occupancy)
fi

# ---- opt (3.5, roteiro 8): variantes de kernel, se existirem ------------------------
if want opt; then
  log "### opt: variantes {$OPT_VARIANTS}"; ensure_ocl
  serial_run "$D_OPT/serial_val" 64 64 100 "$D_OPT/serial_val.dump"
  for v in $OPT_VARIANTS; do
    name=${v%%=*}; file=${v#*=}
    if [[ ! -f $file ]]; then echo "ausente: $file" > "$D_OPT/$name.status"; log "variante '$name': $file não existe (placeholder na tabela)"; continue; fi
    echo "presente: $file" > "$D_OPT/$name.status"
    ( export GOL_KERNEL="$file"
      ocl_run "$D_OPT/${name}_val" 64 64 100 "$LOCAL_DEFAULT" "$D_OPT/${name}_val.dump"
      if [[ $(cat "$D_OPT/${name}_val.rc") == 0 ]] && cmp -s "$D_OPT/serial_val.dump" "$D_OPT/${name}_val.dump"; then echo PASS > "$D_OPT/${name}_val.cmp"; else echo FAIL > "$D_OPT/${name}_val.cmp"; fi
      for i in $(seq 1 "$REPS"); do ocl_run "$D_OPT/${name}_r$i" "$W" "$H" "$ITER" "$LOCAL_DEFAULT"; done )
  done
  ANALYZE+=(opt)
fi

# ---- metrics (3.6, roteiro 9): só tabelas ---------------------------------------------
if want metrics; then
  ANALYZE+=(metrics)
  [[ -n "$(ls "$D_LS"/*.out "$D_MEAS"/*.out 2>/dev/null)" ]] || log "AVISO: sem dados de measure/localsize; rode essas etapas (e serial) antes de metrics."
fi

# ---- compare (3.7, roteiro 10): varredura de N (crossover) + tabela final ---------------
if want compare; then
  log "### compare: N={$SWEEP_SIZES} iter=$SWEEP_ITER, REPS=$SWEEP_REPS, local=$LOCAL_DEFAULT"; ensure_ocl
  for n in $SWEEP_SIZES; do
    serial_run "$D_CMP/serial_N$n" "$n" "$n" "$SWEEP_ITER"
    for i in $(seq 1 "$SWEEP_REPS"); do ocl_run "$D_CMP/ocl_N${n}_r$i" "$n" "$n" "$SWEEP_ITER" "$LOCAL_DEFAULT"; done
  done
  ANALYZE+=(compare)
fi

# ---- monitor (3.8, roteiro 11): amdgpu sysfs | intel sysfs+fdinfo+RAPL | nvidia-smi dmon
if want monitor; then
  log "### monitor (3.8)"; ensure_ocl
  rm -f "$D_MON/indisponivel.txt" "$D_MON/amdgpu_dmon.txt" "$D_MON/dmon.txt" "$D_MON/intel_dmon.txt" "$D_MON/intel_gpu_top.csv"
  AMD_DEV="$(find_amd_drm || true)"; INTEL_DEV="$(find_intel_drm || true)"
  # backend = fabricante do dispositivo OpenCL realmente usado; se não der para saber (ou o
  # backend não estiver disponível), vale a ordem anterior: AMD -> NVIDIA -> Intel
  MON_KIND=""
  case "$(dev_vendor | tr 'A-Z' 'a-z')" in
    *nvidia*) MON_KIND=nvidia;;
    *intel*) MON_KIND=intel;;
    *amd*|*advanced\ micro*) MON_KIND=amd;;
  esac
  case $MON_KIND in
    amd) [[ -n "$AMD_DEV" && -r "$AMD_DEV/gpu_busy_percent" ]] || MON_KIND="";;
    nvidia) command -v nvidia-smi >/dev/null 2>&1 || MON_KIND="";;
    intel) [[ -n "$INTEL_DEV" ]] || MON_KIND="";;
  esac
  if [[ -z $MON_KIND ]]; then
    if [[ -n "$AMD_DEV" && -r "$AMD_DEV/gpu_busy_percent" ]]; then MON_KIND=amd
    elif command -v nvidia-smi >/dev/null 2>&1; then MON_KIND=nvidia
    elif [[ -n "$INTEL_DEV" ]]; then MON_KIND=intel; fi
  fi
  case $MON_KIND in
  amd)
    log "Monitorando GPU AMD via sysfs ($AMD_DEV) a cada ${MON_INTERVAL}s"
    amd_snapshot "$AMD_DEV" > "$D_MON/amdgpu_antes.txt" 2>&1
    amd_max_sclk "$AMD_DEV" > "$D_MON/amdgpu_max_sclk.txt" 2>&1
    (
      trap 'exit 0' TERM INT
      echo "# ts sm pwr pclk mclk gtemp vram_mib gtt_mib"
      while true; do
        amd_sample_line "$AMD_DEV"
        sleep "$MON_INTERVAL"
      done
    ) > "$D_MON/amdgpu_dmon.txt" 2> "$D_MON/dmon.err" &
    DMON=$!; sleep 2
    ( sleep 3; amd_snapshot "$AMD_DEV" > "$D_MON/amdgpu_durante.txt" 2>&1 ) &
    SNAP=$!
    for i in $(seq 1 "$MON_REPEAT"); do ocl_run "$D_MON/run_r$i" "$W" "$H" "$MON_ITER" "$LOCAL_DEFAULT"; done
    sleep 2; wait "$SNAP" 2>/dev/null; kill "$DMON" 2>/dev/null; wait "$DMON" 2>/dev/null
    amd_snapshot "$AMD_DEV" > "$D_MON/amdgpu_depois.txt" 2>&1
    ;;
  nvidia)
    nvidia-smi > "$D_MON/nvidia-smi_antes.txt" 2>&1
    nvidia-smi -q -d CLOCK > "$D_MON/nvidia-smi_clock.txt" 2>&1
    nvidia-smi dmon -i "$NVSMI_ID" -s pucm -d "$MON_INTERVAL" > "$D_MON/dmon.txt" 2> "$D_MON/dmon.err" &
    DMON=$!; sleep 2
    ( sleep 3; nvidia-smi > "$D_MON/nvidia-smi_durante.txt" 2>&1 ) &
    SNAP=$!
    for i in $(seq 1 "$MON_REPEAT"); do ocl_run "$D_MON/run_r$i" "$W" "$H" "$MON_ITER" "$LOCAL_DEFAULT"; done
    sleep 2; wait "$SNAP" 2>/dev/null; kill "$DMON" 2>/dev/null; wait "$DMON" 2>/dev/null
    nvidia-smi > "$D_MON/nvidia-smi_depois.txt" 2>&1
    ;;
  intel)
    log "Monitorando GPU Intel ($INTEL_DEV, driver $(intel_driver "$INTEL_DEV")) a cada ${MON_INTERVAL}s: freq (sysfs), utilização (fdinfo), RAPL"
    intel_snapshot "$INTEL_DEV" > "$D_MON/intel_antes.txt" 2>&1
    intel_read_freq max "$INTEL_DEV" > "$D_MON/intel_max_mhz.txt" 2>/dev/null
    TOP=""
    if command -v intel_gpu_top >/dev/null 2>&1; then      # opcional: utilização/potência do dispositivo inteiro
      timeout 3 intel_gpu_top -c -s 500 > "$D_MON/intel_gpu_top.probe" 2>&1
      if [[ $(grep -c . "$D_MON/intel_gpu_top.probe") -ge 2 ]] && ! grep -qi -E 'fail|permission|denied|error' "$D_MON/intel_gpu_top.probe"; then
        if command -v stdbuf >/dev/null 2>&1; then
          stdbuf -oL intel_gpu_top -c -s "$((MON_INTERVAL*1000))" > "$D_MON/intel_gpu_top.csv" 2> "$D_MON/intel_gpu_top.err" &
        else intel_gpu_top -c -s "$((MON_INTERVAL*1000))" > "$D_MON/intel_gpu_top.csv" 2> "$D_MON/intel_gpu_top.err" & fi
        TOP=$!
      else log "intel_gpu_top indisponível sem privilégio (ver $D_MON/intel_gpu_top.probe); seguindo só com sysfs/fdinfo/RAPL."; fi
    fi
    (
      trap 'exit 0' TERM INT
      echo "# ts_ns eng_ns cyc_busy cyc_tot mem_mib fa fc pkg_uj gfx_uj ptemp"
      while true; do
        intel_sample_line "$INTEL_DEV" "$(pgrep -n -x "$OCL_COMM" 2>/dev/null || true)"
        sleep "$MON_INTERVAL"
      done
    ) > "$D_MON/intel_dmon.txt" 2> "$D_MON/dmon.err" &
    DMON=$!; sleep 2
    ( sleep 3; intel_snapshot "$INTEL_DEV" "$(pgrep -n -x "$OCL_COMM" 2>/dev/null || true)" > "$D_MON/intel_durante.txt" 2>&1 ) &
    SNAP=$!
    for i in $(seq 1 "$MON_REPEAT"); do ocl_run "$D_MON/run_r$i" "$W" "$H" "$MON_ITER" "$LOCAL_DEFAULT"; done
    sleep 2; wait "$SNAP" 2>/dev/null; kill "$DMON" 2>/dev/null; wait "$DMON" 2>/dev/null
    [[ -n $TOP ]] && { kill "$TOP" 2>/dev/null; wait "$TOP" 2>/dev/null; }
    intel_snapshot "$INTEL_DEV" > "$D_MON/intel_depois.txt" 2>&1
    ;;
  *)
    echo "Nenhuma interface de monitoramento disponível (nem amdgpu sysfs, nem nvidia-smi, nem dispositivo Intel em /sys/class/drm)." > "$D_MON/indisponivel.txt"
    log "AVISO: monitoramento indisponível neste dispositivo."
    ;;
  esac
  ANALYZE+=(monitor)
fi

#============================ TABELAS E README ================================
log "### tabelas"
cat > "$OUT/analyze.py" <<'PYEOF'
# -*- coding: utf-8 -*-
import os, re, sys, glob, math, datetime, statistics as st
OUT=os.environ["OUT"]; TAB=OUT+"/tabelas"; CSVD=OUT+"/csv"; NAN=float("nan")
def D(n): return OUT+"/"+n
P={}
for l in open(D("parametros.txt"),errors="ignore"):
    if "=" in l: k,v=l.rstrip("\n").split("=",1); P[k]=v.strip('"')
def pnum(k,default=NAN):
    raw=os.environ.get(k,"")
    if raw=="": raw=P.get(k,"")
    try: return float(raw.strip())
    except ValueError: return default
LOCALS=[int(x) for x in P.get("LOCAL_LIST","32 64 128 256 512").split()]
LDEF=int(P.get("LOCAL_DEFAULT","256") or 256); OPS=pnum("OPS_PER_CELL",70.0)

# ---------------------------------------------------------------- utilitários
def mean(x):
    x=[v for v in x if v==v]; return sum(x)/len(x) if x else NAN
def sd(x):
    x=[v for v in x if v==v]; return st.stdev(x) if len(x)>1 else (0.0 if x else NAN)
def fmt(x,d=3): return "n/d" if x!=x else f"{x:.{d}f}"
def ms(x,d=3,sc=1.0):
    m=mean(x); return "n/d" if m!=m else f"{m*sc:.{d}f} ± {sd(x)*sc:.{d}f}"
def md(h,rows):
    s="| "+" | ".join(h)+" |\n|"+"|".join(["---"]*len(h))+"|\n"
    return s+"".join("| "+" | ".join(str(c) for c in r)+" |\n" for r in rows)
def save(name,title,body):
    t=f"## {title}\n\n{body}\n"; open(f"{TAB}/{name}.md","w").write(t); print(t)
def read(p):
    try: return open(p,errors="ignore").read()
    except OSError: return ""
def rc_of(base):
    t=read(base+".rc").strip(); return int(t) if t.lstrip("-").isdigit() else None
def time_of(p):
    d={}
    for l in read(p).splitlines():
        try:
            if "Elapsed (wall clock)" in l:
                v=[float(x) for x in l.strip().rsplit(" ",1)[1].split(":")]; d["wall"]=sum(x*60**i for i,x in enumerate(reversed(v)))
            elif "User time" in l: d["user"]=float(l.rsplit(" ",1)[1])
            elif "System time" in l: d["sys"]=float(l.rsplit(" ",1)[1])
            elif "Maximum resident" in l: d["rss"]=float(l.rsplit(" ",1)[1])/1024
        except Exception: pass
    return d
def parse_result(base):
    m=re.search(r"^RESULT (.*)$",read(base+".out"),re.M)
    if not m: return None
    r={}
    for kv in m.group(1).split():
        k,v=kv.split("=",1); r[k]=float(v)
    r["time"]=time_of(base+".time"); r["base"]=base; return r
def runs_of(d,prefix):
    out=[]
    for p in sorted(glob.glob(f"{d}/{prefix}_r*.out"),key=lambda z:int(re.search(r"_r(\d+)\.out$",z)[1])):
        b=p[:-4]
        if rc_of(b)==0:
            r=parse_result(b)
            if r: out.append(r)
    return out
def serial_out(base):
    t=read(base+".out"); a=re.search(r"vivas ao final:\s*(\d+)",t); s=re.search(r"Tempo interno de execucao:\s*(\S+)",t)
    return (float(s[1]) if s else NAN, int(a[1]) if a else None)

# métricas de um RESULT (bytes/ns = GB/s)
def kst(r):
    N=r["w"]*r["h"]; g=r["iters"]; ke,kc,kt=r["k_evolve_ns"],r["k_copy_ns"],r["k_total_ns"]
    return dict(bw_comp=g*N*16/kt, bw_log=g*N*48/kt, ev_comp=g*N*8/ke, ev_log=g*N*40/ke, cp=g*N*8/kc,
                gi_ev=g*N*OPS/ke, gi_tot=g*N*OPS/kt, kt=kt, tt=r["t_total_s"])

# ----------------------------------------------------------- dispositivo (host)
# Perfis AMD conhecidos: (maxT_CU, maxWG_CU, regs32_CU, lds_CU, peak_bw_GBs, peak_gflops, descricao)
AMD_PROFILES={
    "610M": (1024, 16, 65536, 65536, 44.0, 486.4,
             "AMD Radeon 610M (RDNA 2 / Mendocino, gfx1037): 2 CUs (1 WGP, 128 stream processors), boost 1900 MHz, LPDDR5-5500 compartilhada 64-bit (44,0 GB/s), pico FP32 486,4 GFLOPS."),
}
def amd_profile(dev):
    nm=(dev.get("nome") or "").upper() if dev else ""
    if "610M" in nm or "MENDOCINO" in nm:
        return AMD_PROFILES["610M"]
    return None

# Intel Xe-LP (Iris Xe / Tiger Lake, Alder Lake...): 16 EUs por dual-subslice (DSS), 7 threads de HW por EU,
# 16 FLOPs FP32/clk/EU (8 ALUs FP32 com FMA), INT32 = 8 ops/clk/EU. CL_DEVICE_MAX_COMPUTE_UNITS conta EUs.
# Fonte: Intel oneAPI GPU Optimization Guide (Xe-LP). Não cobre Arc/Xe-HPG/Xe2 (use as variáveis de ambiente).
XELP_EU_PER_DSS=16; XELP_THREADS_PER_EU=7; XELP_FLOPS_PER_EU_CLK=16
def intel_xelp(dev):
    nm=(dev.get("nome") or "").upper() if dev else ""
    return "INTEL" in nm and ("IRIS(R) XE" in nm or "XE GRAPHICS" in nm) and "ARC" not in nm
def gpu_max_mhz():
    v=pnum("GPU_MAX_MHZ")
    if v==v: return v,"env GPU_MAX_MHZ"
    m=re.search(r"^freq_max_mhz=(\d+)",read(D("00_ambiente/intel_info.txt")),re.M)
    if m: return float(m[1]),"sysfs i915/xe (RP0)"
    m=re.search(r"^\s*Max clock frequency\s+(\d+)\s*MHz",read(D("00_ambiente/clinfo.txt")),re.M)
    if m: return float(m[1]),"clinfo (CL_DEVICE_MAX_CLOCK_FREQUENCY)"
    return NAN,""
def dmi_bw():
    """Estimativa do pico de BW a partir do dmidecode: soma(largura/8 x MT/s) dos módulos instalados."""
    t=read(D("00_ambiente/dmidecode_mem.txt")); tot=0.0; n=0; sp=set(); ty=set(); wd=set()
    for blk in re.split(r"\n\s*\n",t):
        if "Memory Device" not in blk: continue
        sz=re.search(r"^\s*Size:\s*(.*)$",blk,re.M)
        if not sz or not re.match(r"\d+\s*[MGK]B",sz[1].strip()): continue
        w=re.search(r"^\s*Data Width:\s*(\d+)\s*bits",blk,re.M)
        f=(re.search(r"^\s*Configured (?:Memory|Clock) Speed:\s*(\d+)",blk,re.M) or re.search(r"^\s*Speed:\s*(\d+)",blk,re.M))
        if not w or not f: continue
        tp=re.search(r"^\s*Type:\s*(\S+)",blk,re.M)
        tot+=int(w[1])/8*int(f[1])/1000.0; n+=1; sp.add(int(f[1])); wd.add(int(w[1]))
        if tp: ty.add(tp[1])
    if not n: return NAN,""
    return tot,f"{n} módulo(s) {'/'.join(sorted(ty))} x {'/'.join(map(str,sorted(wd)))} bit @ {'/'.join(map(str,sorted(sp)))} MT/s (dmidecode)"

def host_dev(t):
    g=lambda p:(re.search(p,t,re.M) or [None,None])[1]
    d=dict(nome=g(r"^Nome\s*:\s*(.*)$"),vendor=g(r"^Vendor\s*:\s*(.*)$"),versao=g(r"^Versao OpenCL\s*:\s*(.*)$"),
           versao_c=g(r"^Versao OpenCL C\s*:\s*(.*)$"),cu=g(r"^Compute units\s*:\s*(\d+)"),maxwg=g(r"^Max work-group size:\s*(\d+)"),
           maxwi=g(r"^Max work-item sizes:\s*(.*)$"),lmem=g(r"^Memoria local\s*:\s*(\d+)"),gmem=g(r"^Memoria global\s*:\s*(\d+)"))
    m=re.search(r"compute capability (\d+)\.(\d+) \| registradores/bloco (\d+) \| warp (\d+)",t)
    if m: d.update(cc=(int(m[1]),int(m[2])),regs_blk=int(m[3]),warp=int(m[4]))
    m=re.search(r"evolve=(\d+), copy_back=(\d+)\) \| multiplo preferido=(\d+)",t)
    if m: d.update(kwg=min(int(m[1]),int(m[2])),pref=int(m[3]))
    return d if d["nome"] else None
def any_dev():
    for p in [D("07_ocupacao/devinfo.out"),D("00_ambiente/devinfo_host.out")]+sorted(glob.glob(D("04_medicao/*.out"))+glob.glob(D("06_localsize/*.out"))):
        d=host_dev(read(p))
        if d: return d
    return None
PEAK_NOTE=""
def peaks(dev):
    global PEAK_NOTE
    bw,go=pnum("PEAK_BW_GBS"),pnum("PEAK_GOPS")
    ap=amd_profile(dev)
    if dev and intel_xelp(dev):
        mhz,msrc=gpu_max_mhz(); cu=int(dev["cu"] or 0); notes=[]
        if go!=go and mhz==mhz and cu:
            go=cu*XELP_FLOPS_PER_EU_CLK*mhz/1000.0
            notes.append(f"Pico FP32 = {cu} EUs x {XELP_FLOPS_PER_EU_CLK} FLOPs/clk/EU x {mhz:.0f} MHz ({msrc}) = {go:.1f} GFLOPS; o pico INT32 do Xe-LP é metade (8 ops/clk/EU): {go/2:.1f} GIOPS.")
        if bw!=bw:
            b2,bsrc=dmi_bw()
            if b2==b2:
                bw=b2; notes.append(f"Pico de BW **estimado** = {bw:.1f} GB/s: {bsrc}; confira com a especificação do processador (ARK) e, se divergir, defina PEAK_BW_GBS.")
            else: notes.append("Pico de BW n/d: sem dmidecode (exige root). Gere `sudo dmidecode -t memory > resultados/00_ambiente/dmidecode_mem.txt` e rode `./run_all.sh tables`, ou defina PEAK_BW_GBS (GB/s).")
        PEAK_NOTE=" ".join(notes)
    elif ap:
        if bw!=bw: bw=ap[4]
        if go!=go: go=ap[5]
    elif dev and "TITAN RTX" in (dev["nome"] or ""):
        if bw!=bw: bw=672.0
        if go!=go: go=16300.0
    return bw,go
def pct(x,peak): return "n/d" if (x!=x or peak!=peak) else f"{100*x/peak:.2f}%"

NV_CC={(7,5):(1024,16,65536,65536),(7,0):(2048,32,65536,98304),(8,0):(2048,32,65536,167936),
       (8,6):(1536,16,65536,102400),(8,9):(1536,24,65536,102400),(6,1):(2048,32,65536,98304)}

# =================================================================== SEÇÕES
def env():
    d=D("00_ambiente"); cl=read(d+"/clinfo.txt"); hd=host_dev(read(d+"/devinfo_host.out")) or {}
    def c(p): m=re.search(p,cl,re.M); return m[1].strip() if m else "n/d"
    h=lambda k,suf="":(f"{hd[k]}{suf}" if hd.get(k) else "n/d")
    rows=[["Plataforma",c(r"^\s*Platform Name\s+(.*)$"),"(listada no log do host)"],
          ["Nome do dispositivo",c(r"^\s*Device Name\s+(.*)$"),h("nome")],
          ["Versão OpenCL",c(r"^\s*Device Version\s+(.*)$"),h("versao")],
          ["Max compute units",c(r"^\s*Max compute units\s+(\d+)"),h("cu")],
          ["Max work-group size",c(r"^\s*Max work group size\s+(\d+)"),h("maxwg")],
          ["Memória local (B)",c(r"^\s*Local memory size\s+(\d+)"),h("lmem")],
          ["Memória global (B)",c(r"^\s*Global memory size\s+(\d+)"),h("gmem")]]
    b="### Dispositivo OpenCL (clinfo x clGetDeviceInfo no programa host)\n\n"+md(["campo","clinfo","programa host"],rows)
    nm=(hd.get("nome") or "")+c(r"^\s*Device Name\s+(.*)$"); ver=(hd.get("versao") or "")+c(r"^\s*Device Version\s+(.*)$")
    ck=lambda x:"✔" if x else "✘"
    is_amd=("AMD" in nm.upper() or "RADEON" in nm.upper())
    amd_info=read(d+"/amdgpu_info.txt")
    if is_amd:
        chk=[["Dispositivo é AMD Radeon 610M (RDNA 2)",ck("610M" in nm.upper() or "MENDOCINO" in nm.upper()),"iGPU integrada (Ryzen 5 7520U)"],
             ["OpenCL 3.0 suportado",ck("3.0" in ver),hd.get("versao") or c(r"^\s*Device Version\s+(.*)$")],
             ["rusticl.icd em /etc/OpenCL/vendors",ck("rusticl.icd" in read(d+"/vendors.txt")),f"RUSTICL_ENABLE={P.get('RUSTICL_ENABLE','radeonsi')}"],
             ["clinfo disponível",ck("não encontrado" not in cl and cl.strip()!=""),""],
             ["Telemetria amdgpu sysfs disponível",ck("gpu_busy_percent=" in amd_info),"monitoramento 3.8 via /sys/class/drm"]]
        b+="\n### Verificações do ambiente (seção 8 — GPU AMD local)\n\n"+md(["item","status","observação"],chk)
    elif "INTEL" in nm.upper():
        intel_info=read(d+"/intel_info.txt"); v=read(d+"/vendors.txt").lower()
        chk=[["Dispositivo é Intel GPU Xe-LP (Iris Xe)",ck(intel_xelp({"nome":nm})),"iGPU integrada ao processador"],
             ["OpenCL 3.0 suportado",ck("3.0" in ver),hd.get("versao") or c(r"^\s*Device Version\s+(.*)$")],
             ["ICD Intel (NEO) ou rusticl em /etc/OpenCL/vendors",ck("intel" in v or "rusticl" in v),"intel-opencl-icd (compute-runtime)"],
             ["clinfo disponível",ck("não encontrado" not in cl and cl.strip()!=""),""],
             ["Telemetria Intel (sysfs/fdinfo) disponível",ck("driver=" in intel_info and "freq_" in intel_info),"driver: "+((re.search(r"^driver=(.*)$",intel_info,re.M) or [None,"n/d"])[1])+"; monitoramento 3.8 via /sys/class/drm, fdinfo e RAPL"],
             ["dmidecode (memória) disponível",ck("Memory Device" in read(d+"/dmidecode_mem.txt")),"necessário p/ estimar o pico de BW (exige root)"]]
        b+="\n### Verificações do ambiente (seção 8 — GPU Intel local)\n\n"+md(["item","status","observação"],chk)
    else:
        chk=[["Dispositivo é NVIDIA TITAN RTX",ck("TITAN RTX" in nm),"ambiente de referência do enunciado"],
             ["OpenCL 3.0 suportado",ck("3.0" in ver),hd.get("versao") or c(r"^\s*Device Version\s+(.*)$")],
             ["nvidia.icd em /etc/OpenCL/vendors",ck("nvidia.icd" in read(d+"/vendors.txt")),"ICD loader"],
             ["clinfo disponível",ck("não encontrado" not in cl and cl.strip()!=""),""],
             ["nvidia-smi disponível",ck("não encontrado" not in read(d+"/nvidia-smi.txt") and "não aplicável" not in read(d+"/nvidia-smi.txt")),"monitoramento 3.8 NVIDIA"]]
        b+="\n### Verificações do ambiente (seção 8)\n\n"+md(["item","status","observação"],chk)
        if "NVIDIA" not in nm.upper(): b+="\n_✘ em item NVIDIA não invalida a execução: o script segue em outros dispositivos OpenCL (Intel/AMD/CPU)._\n"
    m=lambda p:(re.search(p,read(d+"/lscpu.txt"),re.M) or [None,"n/d"])[1].strip()
    b+="\n### Processador (lscpu) e sistema\n\n"+md(["campo","valor"],[["Modelo",m(r"^Model name:\s*(.*)$")],["Núcleos lógicos",m(r"^CPU\(s\):\s*(.*)$")],
        ["Threads/núcleo",m(r"^Thread\(s\) per core:\s*(.*)$")],["Sistema",(read(d+"/sistema.txt").splitlines() or ["n/d"])[0]]])
    b+="\nSaídas completas: `00_ambiente/clinfo.txt`, `vendors.txt`, `lscpu.txt`, `amdgpu_info.txt`, `intel_info.txt`, `dmidecode_mem.txt` (Intel), `devinfo_host.out`.\n"
    save("00_ambiente","Ambiente (seção 8 / roteiro 2)",b)

def build():
    rows=[]
    for n in ("serial","opencl"):
        cmd=read(D(f"01_build/{n}.cmd")).strip()
        if not cmd: continue
        rc=read(D(f"01_build/{n}.rc")).strip(); lg=read(D(f"01_build/{n}.log"))
        rows.append([n,f"`{cmd}`","OK" if rc=="0" else f"FALHOU (rc={rc})",len(re.findall("warning",lg))])
    if rows: save("01_build","Compilação (3.1)",md(["versão","comando","status","warnings"],rows)+
        "\n> O enunciado mostra `gcc -O2 -g -lOpenCL -o ... .c`; em distribuições com `--as-needed` a biblioteca precisa vir **depois** do fonte, como acima.\n")

def serial():
    rows=[];ts=[]
    for p in sorted(glob.glob(D("02_serial/serial_r*.out"))):
        b=p[:-4]; t,a=serial_out(b); tm=time_of(b+".time")
        if t==t: ts.append(t); rows.append([os.path.basename(b),fmt(t),fmt(tm.get("wall",NAN)),fmt(tm.get("user",NAN)),fmt(tm.get("sys",NAN)),fmt(tm.get("rss",NAN),1),a])
    if not rows: return
    b=md(["execução","tempo interno (s)","wall (time -v)","user (s)","system (s)","Max RSS (MB)","células vivas"],rows)
    b+=f"\n**T_serial médio = {mean(ts):.3f} s (desvio {sd(ts):.3f}; {len(ts)} execução(ões))**\n"
    if mean(ts)<200: b+="\n> ⚠ T_serial < 200 s: o enunciado exige baseline ≥ 200 s com -O2 (aumente a grade ou as iterações).\n"
    save("02_serial","Baseline C serial (3.1.1 / roteiro 1)",b)

def valid():
    rows=[];ok=0;tot=0
    for sp in sorted(glob.glob(D("03_validacao/serial_*.out"))):
        c=os.path.basename(sp)[7:-4]; _,sa=serial_out(sp[:-4])
        for L in LOCALS:
            ob=D(f"03_validacao/ocl_{c}_L{L}"); rc=rc_of(ob)
            if rc is None: continue
            if rc==2: rows.append([c,L,sa,"-","L inválido neste dispositivo"]); continue
            oa=(re.search(r"vivas ao final:\s*(\d+)",read(ob+".out")) or [None,None])[1]
            v=read(ob+".cmp").strip() or "NA"; tot+=1; ok+=(v=="PASS")
            rows.append([c,L,sa,oa,"✔ PASS (grade idêntica)" if v=="PASS" else ("✘ FAIL" if v=="FAIL" else "n/d")])
    if rows: save("03_validacao","Validação contra o serial (3.1.2 / roteiro 4)",md(["caso (w x h x iter)","local size","vivas serial","vivas OpenCL","comparação (cmp da grade final)"],rows)+
        f"\n**{ok}/{tot} comparações idênticas.** Problema inteiro: comparação exata (a tolerância de 1e-6 do enunciado não se aplica).\n")

def meas_table(runs,title_sfx=""):
    r0=runs[0]; N=int(r0["w"]*r0["h"])
    cfg=f"Grade {int(r0['w'])}x{int(r0['h'])}, {int(r0['iters'])} gerações, local={int(r0['local'])}, global={int(r0['global'])} ({int(r0['global']/r0['local'])} grupos)\n\n"
    rows=[]
    for i,r in enumerate(runs,1):
        rows.append([i,fmt(r["t_setup_s"],4),fmt(r["t_write_s"]*1e3,3),fmt(r["t_loop_s"],4),f"{r['k_evolve_ns']:.0f}",f"{r['k_copy_ns']:.0f}",
                     f"{r['k_total_ns']:.0f}",fmt(r["t_read_s"]*1e3,3),fmt(r["t_total_s"],4),fmt(r["t_total_s"]-r["k_total_ns"]/1e9,4)])
    g=lambda k,s=1.0:[r[k]*s for r in runs]
    rows.append(["**média ± dp**",ms(g("t_setup_s"),4),ms(g("t_write_s"),3,1e3),ms(g("t_loop_s"),4),ms(g("k_evolve_ns"),0),ms(g("k_copy_ns"),0),ms(g("k_total_ns"),0),
                 ms(g("t_read_s"),3,1e3),ms(g("t_total_s"),4),ms([r["t_total_s"]-r["k_total_ns"]/1e9 for r in runs],4)])
    return cfg,md(["exec","T_setup (s)","T_write HtoD (ms)","T_laço host (s)","T_kernel evolve (ns)","T_kernel copy (ns)","T_kernel total (ns)","T_read DtoH (ms)","T_total (s)","T_total − T_kernel (s)"],rows)

def measure():
    runs=runs_of(D("04_medicao"),"run")
    if not runs: return
    cfg,t=meas_table(runs)
    b=cfg+"### T_kernel (eventos OpenCL) e T_total (clock_gettime no host)\n\n"+t
    b+="\nT_kernel = soma de (END − START) de todos os lançamentos (`evolve` + `copy_back`); T_total = do início do setup ao fim da leitura (inclui contexto, build do kernel, HtoD, laço, DtoH).\n"
    mk=lambda k:mean([r[k] for r in runs]); tt=mk("t_total_s"); kt=mk("k_total_ns")/1e9
    parts=[("Setup (plataforma, contexto, build, buffers)",mk("t_setup_s")),("Transferência HtoD",mk("t_write_s")),("Kernel (soma dos eventos)",kt),
           ("Overhead de lançamento/filas (T_laço − T_kernel)",mk("t_loop_s")-kt),("Transferência DtoH",mk("t_read_s"))]
    rest=tt-sum(v for _,v in parts); parts.append(("Outros (contagem de tempo fora das fases)",rest))
    b+="\n### Classificação dos custos (média, kernel x transferência x setup)\n\n"+md(["componente","tempo (s)","% do T_total"],[[n,fmt(v,5),fmt(100*v/tt,2)] for n,v in parts])
    dv=any_dev(); nmu=((dv or {}).get("nome") or "").upper()
    if amd_profile(dv): mn="Em iGPU (AMD Radeon 610M) não há barramento PCIe discreto (memória compartilhada LPDDR5): `HtoD/DtoH` refletem cópia em memória do sistema."
    elif "INTEL" in nmu: mn="Em iGPU Intel não há barramento PCIe discreto (memória compartilhada com o sistema): `HtoD/DtoH` refletem cópia em memória do sistema."
    elif "NVIDIA" in nmu or (dv or {}).get("cc"): mn="Em GPU discreta NVIDIA, `HtoD/DtoH` trafegam pelo barramento PCIe."
    else: mn="Em iGPU não há PCIe (memória compartilhada): `HtoD/DtoH` refletem cópia em memória do sistema."
    b+=f"\n**Custo de transferências + setup = T_total − T_kernel = {tt-kt:.4f} s ({100*(tt-kt)/tt:.1f}% do T_total).** \n{mn}\n"
    save("04_medicao","Medição de tempo: eventos OpenCL e host (3.2.1 / 3.2.2 / roteiro 5)",b)

def timex():
    runs=runs_of(D("05_time"),"run")
    if not runs: return
    rows=[]
    for i,r in enumerate(runs,1):
        t=r["time"]; rows.append([i,fmt(r["t_total_s"],4),fmt(r["k_total_ns"]/1e9,4),fmt(t.get("wall",NAN),3),fmt(t.get("user",NAN),2),fmt(t.get("sys",NAN),2),fmt(t.get("rss",NAN),1),fmt(t.get("wall",NAN)-r["t_total_s"],3)])
    g=lambda f:[f(r) for r in runs]
    rows.append(["**média ± dp**",ms(g(lambda r:r["t_total_s"]),4),ms(g(lambda r:r["k_total_ns"]/1e9),4),ms(g(lambda r:r["time"].get("wall",NAN)),3),
                 ms(g(lambda r:r["time"].get("user",NAN)),2),ms(g(lambda r:r["time"].get("sys",NAN)),2),ms(g(lambda r:r["time"].get("rss",NAN)),1),
                 ms(g(lambda r:r["time"].get("wall",NAN)-r["t_total_s"]),3)])
    r0=runs[0]
    b=f"Grade {int(r0['w'])}x{int(r0['h'])}, {int(r0['iters'])} gerações, local={int(r0['local'])}\n\n"+md(
        ["exec","T_total host (s)","T_kernel eventos (s)","wall time -v (s)","user (s)","system (s)","Max RSS (MB)","wall − T_total (s)"],rows)
    b+=("\n> **Leitura:** o `wall` do /usr/bin/time cobre o processo inteiro (carga do driver/ICD, exit); por isso supera o T_total medido dentro do programa. "
        "`user`/`system` incluem as threads do runtime/driver (e o spin-wait do `clFinish`); Max RSS é memória do **host** (a memória do dispositivo não aparece). "
        "O tempo de kernel só é obtido pelos eventos OpenCL.\n")
    save("05_time","Medição externa com /usr/bin/time -v (3.2.3)",b)

def ls_data():
    data={}
    for L in LOCALS:
        rs=runs_of(D("06_localsize"),f"L{L}")
        inval=any(read(f).strip()=="2" for f in glob.glob(D(f"06_localsize/L{L}_r*.rc")))
        data[L]=(rs,inval)
    return data
def localsize():
    data=ls_data(); rows=[];csv="local,global,kernel_ns,kernel_sd,total_ms,total_sd,bw_gbs\n";best=None;bt=None
    for L in LOCALS:
        rs,inv=data[L]
        if inv: rows.append([L,"-","-","inválido (excede o limite do dispositivo/kernel)","-","-"]); continue
        if not rs: rows.append([L,"-","-","(sem dados)","-","-"]); continue
        kt=[r["k_total_ns"] for r in rs]; tt=[r["t_total_s"]*1e3 for r in rs]; bw=[kst(r)["bw_comp"] for r in rs]; bl=[kst(r)["bw_log"] for r in rs]
        rows.append([L,f"{int(rs[0]['global'])} ({int(rs[0]['global']/L)} grupos)",ms(kt,0),ms(tt,2),ms(bw,2),ms(bl,2)])
        csv+=f"{L},{int(rs[0]['global'])},{mean(kt):.0f},{sd(kt):.0f},{mean(tt):.3f},{sd(tt):.3f},{mean(bw):.3f}\n"
        if best is None or mean(kt)<best[1]: best=(L,mean(kt))
        if bt is None or mean(tt)<bt[1]: bt=(L,mean(tt))
    if not any(r[2]!="-" for r in rows): return
    open(CSVD+"/localsize.csv","w").write(csv)
    r0=next(rs[0] for rs,_ in data.values() if rs)
    b=f"Grade {int(r0['w'])}x{int(r0['h'])}, {int(r0['iters'])} gerações; global = menor múltiplo do local ≥ N células. Média ± desvio de {len(next(rs for rs,_ in data.values() if rs))} execuções.\n\n"
    b+=md(["local size","NDRange global","T_kernel (ns)","T_total (ms)","BW efetiva compulsória (GB/s)","BW efetiva lógica (GB/s)"],rows)
    if best: b+=f"\n**Menor T_kernel: local={best[0]} ({best[1]:.0f} ns). Menor T_total: local={bt[0]} ({bt[1]:.1f} ms).**\n"
    dev=any_dev()
    if dev: b+=f"\nContexto: {dev['cu']} compute units, max work-group {dev['maxwg']} (ver tabela de ocupação 3.4).\n"
    b+=("\n**Discussão:** relacionar o melhor local size à ocupação (3.4) e ao nº de compute units: poucos work-items por grupo subutilizam a CU (limite de blocos residentes); "
        "grupos muito grandes reduzem a granularidade de escalonamento. O T_total varia pouco com o local size porque é dominado por setup e overhead de lançamento.\n")
    save("06_localsize","Variação do local size (3.3 / roteiro 6)",b)

def occupancy():
    dev=host_dev(read(D("07_ocupacao/devinfo.out"))) or any_dev()
    if not dev: return
    b=md(["parâmetro (clGetDeviceInfo)","valor"],[["Nome",dev["nome"]],["Vendor",dev["vendor"]],["Versão OpenCL",dev["versao"]],["CL_DEVICE_MAX_COMPUTE_UNITS",dev["cu"]],
        ["CL_DEVICE_MAX_WORK_GROUP_SIZE",dev["maxwg"]],["CL_DEVICE_MAX_WORK_ITEM_SIZES",dev["maxwi"]],["CL_DEVICE_LOCAL_MEM_SIZE (B)",dev["lmem"]],
        ["CL_DEVICE_GLOBAL_MEM_SIZE (B)",dev["gmem"]],["CL_KERNEL_WORK_GROUP_SIZE (kernel)",dev.get("kwg","n/d")],["Múltiplo preferido de work-group",dev.get("pref","n/d")]])
    if dev.get("cc"): b+=f"\nNVIDIA: compute capability {dev['cc'][0]}.{dev['cc'][1]}, registradores/bloco {dev['regs_blk']}, warp {dev['warp']}.\n"
    ap=amd_profile(dev); ip=intel_xelp(dev)
    ref=NV_CC.get(dev.get("cc"))
    warp=int(pnum("WARP_SIZE")) if pnum("WARP_SIZE")==pnum("WARP_SIZE") else dev.get("warp",dev.get("pref",32))
    unit="CU"; wname="warps" if dev.get("cc") else "wavefronts"; nunits=int(dev["cu"] or 0); prof=None
    if ip:
        # unidade de ocupação = DSS (um work-group executa dentro de um único DSS e ocupa vários EUs)
        unit="DSS"; wname="threads de HW"; eus=int(dev["cu"] or 0); nunits=eus/XELP_EU_PER_DSS if eus else 0
        prof=(XELP_EU_PER_DSS*XELP_THREADS_PER_EU*warp,None,None,int(dev["lmem"]) if dev.get("lmem") else None)
        b+=(f"\nIntel Xe-LP: CL_DEVICE_MAX_COMPUTE_UNITS = {eus} conta **EUs**; {XELP_EU_PER_DSS} EUs formam um dual-subslice (DSS) -> {nunits:g} DSS; "
            f"{XELP_THREADS_PER_EU} threads de hardware por EU, cada uma executando um sub-grupo de {warp} work-items (SIMD{warp} = múltiplo preferido do kernel). "
            "A ocupação abaixo é calculada **por DSS**.\n")
        src_arch="perfil Xe-LP (7 threads/EU x 16 EUs/DSS x SIMD do kernel; doc. Intel oneAPI) ou env"
    elif ap:
        prof=ap
        b+="\n"+ap[6]+"\n"
        src_arch="perfil arquitetural AMD RDNA 2 (ou env)"
    elif "TITAN RTX" in (dev["nome"] or ""):
        prof=ref
        b+="\nValores esperados no enunciado para a TITAN RTX: 72 SMs, 4608 CUDA cores, 24 GB, 672 GB/s, 16,3 TFLOPS FP32.\n"
        src_arch="tabela NVIDIA por compute capability (ou env)"
    else:
        prof=ref
        src_arch="env MAX_THREADS_PER_CU / tabela de arquitetura"
    def pv(k,i):
        v=pnum(k)
        if v==v: return int(v)
        return prof[i] if prof else None
    maxT,maxB,regs,lmem=pv("MAX_THREADS_PER_CU",0),pv("MAX_WG_PER_CU",1),pv("REGS_PER_CU",2),pv("LOCAL_MEM_PER_CU",3)
    R=pnum("KERNEL_REGS")
    if R!=R and ap: R=24.0          # perfil AMD: 24 VGPRs (ACO_DEBUG=perfinfo) do kernel base
    KL=pnum("KERNEL_LOCAL_BYTES",0.0)
    if ip:
        t_maxB="n/d (sem limite documentado; um grupo ocupa >=1 thread de HW)"; t_regs="n/d (GRF fixo por thread de HW; não limita a ocupação)"
        t_lmem="memória local do dispositivo (CL_DEVICE_LOCAL_MEM_SIZE)"; t_R="n/d (não consultável via OpenCL padrão; Intel: GRF fixo por thread)"
    else:
        t_maxB=t_regs="n/d"; t_lmem="n/d"; t_R="n/d (não consultável via OpenCL padrão; informe KERNEL_REGS, ex.: do PTX/ptxas -v ou ACO_DEBUG=perfinfo)"
    b+=f"\n### Parâmetros de ocupação adotados (unidade = {unit})\n\n"+md(["parâmetro","valor","origem"],[
        [f"work-items residentes máx. por {unit}",maxT if maxT else "n/d",f"MAX_THREADS_PER_CU / {src_arch}"],
        [f"work-groups residentes máx. por {unit}",maxB if maxB else t_maxB,f"MAX_WG_PER_CU / {src_arch}"],
        [f"registradores por {unit}",regs if regs else t_regs,f"REGS_PER_CU / {src_arch}"],
        [f"memória local por {unit} (B)",lmem if lmem else t_lmem,f"LOCAL_MEM_PER_CU / {src_arch}"],
        ["tamanho de warp/wavefront/sub-grupo",warp,"WARP_SIZE ou múltiplo preferido do kernel (clGetKernelWorkGroupInfo)"],
        ["registradores por work-item (kernel)",fmt(R,0) if R==R else t_R,"KERNEL_REGS (padrão do perfil AMD: 24)"],
        ["memória local por work-group (B)",fmt(KL,0)+(" (kernel base não usa __local)" if KL==0 else ""),"KERNEL_LOCAL_BYTES"]])
    N=int(P.get("W","500"))*int(P.get("H","500")); cu=int(dev["cu"] or 0); rows=[]
    lim=min(int(dev["maxwg"] or 0),dev.get("kwg",10**9))
    for L in LOCALS:
        grp=math.ceil(N/L)
        if L>lim: rows.append([L,grp,"-","-","-","-","-","inválido (excede o limite)"]); continue
        if not maxT: rows.append([L,grp,fmt(grp/nunits if nunits else NAN,1),"n/d","n/d","n/d","n/d","n/d (informe MAX_THREADS_PER_CU)"]); continue
        w_thr=maxT//L; w_blk=maxB or 10**9
        w_reg=int(regs//(R*math.ceil(L/warp)*warp)) if (regs and R==R and R>0) else 10**9
        w_lm=int(lmem//KL) if (lmem and KL>0) else 10**9
        wg=min(w_thr,w_blk,w_reg,w_lm); lims={f"work-items/{unit}":w_thr,f"work-groups/{unit}":w_blk,"registradores":w_reg,"memória local":w_lm}
        who=", ".join(k for k,v in lims.items() if v==wg and v<10**9)
        rows.append([L,grp,fmt(grp/nunits if nunits else NAN,1),wg,wg*L,f"{100*wg*L/maxT:.1f}%",f"{100*wg*L/warp/(maxT/warp):.1f}%",who])
    b+="\n### Ocupação teórica por local size\n\n"+md(["local size","grupos no NDRange",f"grupos por {unit}",f"work-groups ativos/{unit}",f"work-items ativos/{unit}","ocupação teórica",f"({wname} ativos/máx.)","fator limitante"],rows)
    b+=(f"\nOcupação teórica = work-items ativos por {unit} / máximo suportado, limitada por: work-items/{unit}, work-groups/{unit}, registradores e memória local. "
        "O kernel base **não usa `__local`**, então a memória local não limita; um kernel com tiling reduz o nº de grupos residentes conforme `KERNEL_LOCAL_BYTES`. "
        "Sem `KERNEL_REGS` o limite por registradores não é considerado (ocupação pode estar superestimada).\n")
    if ip: b+="\n> Na Intel o limite prático é o nº de threads de hardware (7 por EU): como o GRF é alocado por thread e não por work-item, o consumo de registradores só afeta a ocupação se provocar mudança de SIMD ou spill. Os valores são um modelo teórico do Xe-LP, não uma medição.\n"
    save("07_ocupacao","Ocupação teórica (3.4 / roteiro 7)",b)

def opt():
    names=[v.split("=",1)[0] for v in P.get("OPT_VARIANTS","").split() if "=" in v]
    if not names or not glob.glob(D("08_otimizacoes/*.status")): return
    base=None;rows=[]
    desc={"baseline":"kernel ingênuo (sem otimizações)","coalescencia":"3.5.1 coalescência","local":"3.5.2 __local + barrier","constant":"3.5.3 __constant"}
    for n in names:
        stt=read(D(f"08_otimizacoes/{n}.status")).strip()
        if not stt: continue
        if stt.startswith("ausente"): rows.append([n,desc.get(n,""),"não implementada","-","-","-","-","-"]); continue
        rs=runs_of(D("08_otimizacoes"),n); v=read(D(f"08_otimizacoes/{n}_val.cmp")).strip()
        if not rs: rows.append([n,desc.get(n,""),"sem dados","✔" if v=="PASS" else "✘","-","-","-","-"]); continue
        kt=mean([r["k_total_ns"] for r in rs]); bw=[kst(r)["bw_comp"] for r in rs]
        if n=="baseline": base=kt
        rows.append([n,desc.get(n,""),"implementada","✔ PASS" if v=="PASS" else "✘ FAIL",ms([r["k_total_ns"] for r in rs],0),
                     fmt(base/kt,2) if base else "n/d",ms(bw,2),ms([r["t_total_s"]*1e3 for r in rs],1)])
    if rows: save("08_otimizacoes","Otimizações de memória (3.5 / roteiro 8)",md(
        ["variante","descrição","status","validação vs serial","T_kernel (ns)","speedup de kernel vs baseline","BW efetiva comp. (GB/s)","T_total (ms)"],rows)+
        "\nO script procura `gol_kernel_coalesc.cl`, `gol_kernel_local.cl` e `gol_kernel_constant.cl` (ou `OPT_VARIANTS=\"nome=arquivo ...\"`). "
        "Cada variante deve manter os kernels `evolve` e `copy_back` com os mesmos argumentos do host (variantes com argumentos extras exigem estender o host). "
        "Exigência do enunciado: pelo menos 2 otimizações com impacto mensurado.\n")

def tserial():
    ts=[]
    for p in sorted(glob.glob(D("02_serial/serial_r*.out"))):
        t,_=serial_out(p[:-4])
        if t==t: ts.append(t)
    return ts
def best_data():
    d=ls_data(); out={L:rs for L,(rs,i) in d.items() if rs}
    if not out:
        m=runs_of(D("04_medicao"),"run")
        if m: out={int(m[0]["local"]):m}
    return out
def metrics():
    data=best_data()
    if not data: return
    dev=any_dev(); pbw,pgo=peaks(dev); ts=mean(tserial())
    r0=next(iter(data.values()))[0]; N=int(r0["w"]*r0["h"]); g=int(r0["iters"])
    rows=[];rows2=[];rows3=[];csv="local,bw_comp,bw_log,giops_ev,speedup_total,speedup_kernel\n"
    for L,rs in sorted(data.items()):
        k=[kst(r) for r in rs]; G=lambda key:[x[key] for x in k]
        rows.append([L,ms(G("ev_comp"),2),ms(G("ev_log"),2),ms(G("cp"),2),ms(G("bw_comp"),2),pct(mean(G("bw_comp")),pbw),ms(G("bw_log"),2),pct(mean(G("bw_log")),pbw)])
        rows2.append([L,ms(G("gi_ev"),2),pct(mean(G("gi_ev")),pgo),ms(G("gi_tot"),2),pct(mean(G("gi_tot")),pgo)])
        kt=[r["k_total_ns"]/1e9 for r in rs]; tt=[r["t_total_s"] for r in rs]; sl=[r["t_total_s"]-r["t_setup_s"] for r in rs]
        rows3.append([L,fmt(ts,3),ms(tt,4),ms(kt,4),fmt(ts/mean(tt),2),fmt(ts/mean(kt),2),fmt(ts/mean(sl),2)])
        csv+=f"{L},{mean(G('bw_comp')):.3f},{mean(G('bw_log')):.3f},{mean(G('gi_ev')):.3f},{ts/mean(tt):.3f},{ts/mean(kt):.3f}\n"
    open(CSVD+"/metricas.csv","w").write(csv)
    pk=lambda v,u:("n/d (informe PEAK_*)" if v!=v else f"{v:g} {u}")
    b=f"Grade {int(r0['w'])}x{int(r0['h'])}, {g} gerações, N={N:,} células. Picos de referência: BW={pk(pbw,'GB/s')}; FP32={pk(pgo,'GFLOPS')}.\n\n"
    if PEAK_NOTE: b+=PEAK_NOTE+"\n\n"
    b+=("### 3.6.1 Largura de banda efetiva = (bytes lidos + escritos na memória global) / T_kernel\n\n"
        "Duas definições (reportadas lado a lado): **compulsória** = 1 leitura + 1 escrita de `uint` por célula (evolve 8 B/célula; copy 8 B/célula) e "
        "**lógica** = 9 leituras da vizinhança + 1 escrita (evolve 40 B/célula; as leituras repetidas são absorvidas pelo cache, então a lógica pode superar o pico). "
        "As colunas `total` usam T_kernel = evolve + copy.\n\n")
    b+=md(["local","evolve comp. (GB/s)","evolve lógica (GB/s)","copy (GB/s)","total comp. (GB/s)","% do pico (comp.)","total lógica (GB/s)","% do pico (lógica)"],rows)
    b+=("\n### 3.6.2 Desempenho aritmético (GIOPS = operações inteiras / T_kernel)\n\n"
        f"O Game of Life não usa ponto flutuante: reporta-se **GIOPS**. Modelo de contagem por célula/geração = **{OPS:g} ops** (por vizinho: 2 somas de wrap, 2 módulos, 1 multiplicação, 1 soma de índice, 1 incremento condicional = 7 × 9 = 63; "
        f"+1 decremento, +4 da regra B3/S23, +2 de `gid/w` e `gid%w`); `copy_back` não tem aritmética. O pico de referência ({pk(pgo,'GFLOPS')}) é de FP32; "
        "módulo/divisão inteiros custam várias instruções, logo a comparação é apenas indicativa. Ajuste com `OPS_PER_CELL`.\n\n")
    b+=md(["local","GIOPS (T_evolve)","% do pico","GIOPS (T_kernel total)","% do pico"],rows2)
    b+=("\n### 3.6.3 Speedup\n\n"
        "Speedup = T_serial / T_total_opencl; Speedup_kernel = T_serial / T_kernel (sem transferências nem setup); `sem setup` = T_serial / (T_total − T_setup). "
        f"T_serial = tempo interno médio do serial ({fmt(ts,3)} s; {len(tserial())} execução(ões)).\n\n")
    b+=md(["local","T_serial (s)","T_total OpenCL (s)","T_kernel (s)","Speedup","Speedup_kernel","Speedup sem setup"],rows3)
    b+=("\n**Diferença Speedup x Speedup_kernel:** o segundo ignora setup (plataforma, contexto, build do kernel), transferências e overhead de lançamento; "
        "é o ganho do kernel isolado. O primeiro é o ganho percebido pelo usuário e é limitado pelo custo fixo, que não escala com o nº de gerações.\n")
    save("09_metricas","Métricas de desempenho (3.6 / roteiro 9)",b)

def sweep():
    rows=[]
    for n in [int(x) for x in P.get("SWEEP_SIZES","").split()]:
        sb=D(f"10_comparacao/serial_N{n}"); st_,sa=serial_out(sb)
        rs=runs_of(D("10_comparacao"),f"ocl_N{n}")
        if st_!=st_ or not rs: continue
        oa=(re.search(r"vivas ao final:\s*(\d+)",read(rs[0]["base"]+".out")) or [None,None])[1]
        rows.append(dict(n=n,ts=st_,tt=mean([r["t_total_s"] for r in rs]),ts_=mean([r["t_total_s"]-r["t_setup_s"] for r in rs]),
                         tk=mean([r["k_total_ns"]/1e9 for r in rs]),ok=(str(sa)==str(oa))))
    return rows
def cross(rows,key):
    c=None
    for r in reversed(rows):
        if r["ts"]>r[key]: c=r["n"]
        else: break
    return c
def readconf():
    c={}
    for l in read(P.get("PREV_CONF","")).splitlines():
        if "=" in l and not l.strip().startswith("#"):
            k,v=l.split("=",1); c[k.strip()]=v.strip()
    return c
def compare():
    conf=readconf(); sw=sweep(); ts=tserial()
    sw_wall=mean([time_of(b[:-4]+".time").get("wall",NAN) for b in glob.glob(D("02_serial/serial_r*.out"))])
    tw=runs_of(D("05_time"),"run"); tm=runs_of(D("04_medicao"),"run")
    if tw: ow=mean([r["time"].get("wall",NAN) for r in tw]); osrc="wall do /usr/bin/time (etapa 3.2.3)"; ttot=mean([r["t_total_s"] for r in tw]); kt=mean([r["k_total_ns"]/1e9 for r in tw])
    elif tm: ow=mean([r["t_total_s"] for r in tm]); osrc="T_total medido no host (3.2.2)"; ttot=ow; kt=mean([r["k_total_ns"]/1e9 for r in tm])
    else: ow=ttot=kt=NAN; osrc="sem dados (rode measure/time)"
    sref=sw_wall if (sw_wall==sw_wall and sw_wall>0) else mean(ts)
    def val(k):
        try: return float(conf.get(k) or P.get(k,"") or "nan")
        except ValueError: return NAN
    ph="⟨preencher⟩"
    def row(nm,w,note):
        return [nm,fmt(w,3) if w==w else ph,("1.00" if nm.startswith("C serial") and w==w else (fmt(sref/w,2) if (w==w and w>0 and sref==sref) else ph)),note]
    rows=[row("C serial (Trabalho 2)",sref,"baseline desta execução (/usr/bin/time -v); a coluna de speedup usa esta linha como T_serial"),
          row("OpenMP, 4 threads (Trabalho 2)",val("OPENMP_WALL_S"),conf.get("OPENMP_NOTE") or "dado do trabalho anterior (dados_anteriores.conf)"),
          row("MPI, 4 processos (Trabalho 3)",val("MPI_WALL_S"),conf.get("MPI_NOTE") or "dado do trabalho anterior (dados_anteriores.conf)"),
          row("OpenCL/GPU (este trabalho)",ow,f"T_total: {osrc}; inclui setup, transferências e kernel"),
          row("OpenCL/GPU, só kernel",kt,"T_kernel (eventos) - ignora setup e transferências")]
    b="### Tabela comparativa final\n\n"+md(["versão","wall-clock time (s)","speedup vs C serial","observações"],rows)
    b+="\n> Compare versões na **mesma máquina** e com os mesmos parâmetros (grade e iterações); preencha `dados_anteriores.conf` com os tempos do OpenMP e do MPI e rode `./run_all.sh tables`.\n"
    if sw:
        trows=[[r["n"],f"{r['n']*r['n']:,}",fmt(r["ts"],4),fmt(r["tt"],4),fmt(r["ts_"],4),fmt(r["tk"],5),fmt(r["ts"]/r["tt"],2),fmt(r["ts"]/r["ts_"],2),
                "GPU" if r["ts"]>r["tt"] else "CPU","✔" if r["ok"] else "✘"] for r in sw]
        c1,c2=cross(sw,"tt"),cross(sw,"ts_")
        b+=f"\n### Crossover point (N x N, {P.get('SWEEP_ITER')} gerações, local={LDEF})\n\n"+md(
            ["N","células","T_serial (s)","T_total GPU (s)","T_total GPU sem setup (s)","T_kernel (s)","speedup total","speedup sem setup","mais rápido (total)","vivas = serial"],trows)
        f=lambda c:f"N = {c}" if c else "não encontrado no intervalo testado"
        b+=f"\n**Crossover (T_total, com setup): {f(c1)}.  Crossover sem o setup fixo: {f(c2)}.**\n"
        b+=("\n**Discussão:** para N pequeno o custo fixo (descoberta de plataforma, contexto, build do kernel, filas, 2 lançamentos por geração) supera o tempo de computação, "
            "e o serial vence; a GPU só compensa quando o trabalho por geração amortiza esses custos. O crossover depende do nº de gerações (aqui "
            f"{P.get('SWEEP_ITER')}): mais gerações deslocam o ponto para N menores. A GPU favorece algoritmos embaraçosamente paralelos e limitados por banda (como este, sem dependência entre células "
            "dentro de uma geração); sofre com dependências seriais longas e pouco paralelismo (a dependência entre gerações aqui é resolvida por lançamentos sequenciais).\n")
        csv="N,serial_s,gpu_total_s,gpu_sem_setup_s,gpu_kernel_s\n"+"".join(f"{r['n']},{r['ts']:.6f},{r['tt']:.6f},{r['ts_']:.6f},{r['tk']:.6f}\n" for r in sw)
        open(CSVD+"/crossover.csv","w").write(csv)
    else: b+="\n### Crossover point\n\n_Sem dados da varredura de N: rode `./run_all.sh compare`._\n"
    save("10_comparacao","Comparação com trabalhos anteriores e crossover (3.7 / roteiro 10)",b)

def monitor():
    d=D("11_monitoramento")
    if os.path.exists(d+"/intel_dmon.txt"):
        cols=None; raw=[]
        for l in read(d+"/intel_dmon.txt").splitlines():
            if l.startswith("#"): cols=l[1:].split(); continue
            v=l.split()
            if cols and len(v)==len(cols):
                try: raw.append({c:(float(x) if x!="-" else NAN) for c,x in zip(cols,v)})
                except ValueError: pass
        if len(raw)<2: return
        ok=lambda x:x==x
        smp=[]
        for p,q in zip(raw,raw[1:]):
            dt=(q["ts_ns"]-p["ts_ns"])/1e9
            if dt<=0: continue
            dcb=q["cyc_busy"]-p["cyc_busy"]; dct=q["cyc_tot"]-p["cyc_tot"]; dns=q["eng_ns"]-p["eng_ns"]
            if ok(dcb) and ok(dct) and dct>0 and dcb>=0: sm=min(100.0,100*dcb/dct)
            elif ok(dns) and dns>=0: sm=min(100.0,100*dns/(dt*1e9))
            else: sm=NAN
            pw=lambda k:((q[k]-p[k])/dt/1e6 if ok(q[k]) and ok(p[k]) and q[k]>=p[k] else NAN)
            smp.append(dict(sm=sm,pkg=pw("pkg_uj"),gfx=pw("gfx_uj"),fa=q["fa"],fc=q["fc"],mem=q["mem_mib"],t=(q["ptemp"]/1000.0 if ok(q["ptemp"]) else NAN)))
        act=[r for r in smp if ok(r["sm"]) and r["sm"]>0] or smp
        g=lambda s_,k:[r[k] for r in s_]
        mx=lambda x:max([v for v in x if v==v],default=NAN)
        txt=read(d+"/intel_max_mhz.txt").strip()
        maxclk=float(txt) if txt.replace(".","",1).isdigit() else gpu_max_mhz()[0]
        drv=(re.search(r"^driver=(.*)$",read(d+"/intel_antes.txt"),re.M) or [None,"n/d"])[1]
        nact=len([r for r in smp if ok(r["sm"]) and r["sm"]>0])
        tbl=[["intervalos de amostragem (total / com GPU ativa, util>0)",f"{len(smp)} / {nact}"],
             ["utilização média do engine render/compute pelo processo OpenCL - fdinfo (%) (amostras ativas)",fmt(mean(g(act,"sm")),1)],
             ["potência do pacote (RAPL package) média / máxima (W)",f"{fmt(mean(g(act,'pkg')),2)} / {fmt(mx(g(smp,'pkg')),2)}"],
             ["potência dos gráficos (RAPL uncore) média / máxima (W)",f"{fmt(mean(g(act,'gfx')),2)} / {fmt(mx(g(smp,'gfx')),2)}"],
             ["clock gráfico real (act) médio / máximo (MHz)",f"{fmt(mean(g(act,'fa')),0)} / {fmt(mx(g(smp,'fa')),0)}"],
             ["clock gráfico solicitado (cur) médio / máximo (MHz)",f"{fmt(mean(g(act,'fc')),0)} / {fmt(mx(g(smp,'fc')),0)}"],
             ["clock gráfico máximo do dispositivo (MHz)",fmt(maxclk,0)],
             ["temperatura do pacote CPU+iGPU máxima (°C)",fmt(mx(g(smp,'t')),1)],
             ["memória de sistema alocada pelo processo na GPU (MiB) média / máxima",f"{fmt(mean(g(act,'mem')),1)} / {fmt(mx(g(smp,'mem')),1)}"]]
        # intel_gpu_top (opcional): utilização/potência do dispositivo inteiro
        try:
            tl=[l for l in read(d+"/intel_gpu_top.csv").splitlines() if l.strip()]
            hi=next(i for i,l in enumerate(tl) if re.search(r"[A-Za-z]",l.split(",")[0]))
            hc=[c.strip() for c in tl[hi].split(",")]; rr=[]
            for l in tl[hi+1:]:
                v=l.split(",")
                if len(v)==len(hc):
                    try: rr.append(dict(zip(hc,[float(x) for x in v])))
                    except ValueError: pass
            if rr:
                col=lambda n:[r.get(n,NAN) for r in rr]
                eng=[max(r.get("RCS %",0.0),r.get("CCS %",0.0)) for r in rr]; ae=[x for x in eng if x>0] or eng
                tbl+=[["[intel_gpu_top] utilização do engine render/compute, dispositivo inteiro (%) média (ativas) / máxima",f"{fmt(mean(ae),1)} / {fmt(mx(eng),1)}"],
                      ["[intel_gpu_top] potência GPU / pacote máxima (W)",f"{fmt(mx(col('Power W gpu')),2)} / {fmt(mx(col('Power W pkg')),2)}"],
                      ["[intel_gpu_top] clock real máximo (MHz)",fmt(mx(col("Freq MHz act")),0)]]
        except StopIteration: pass
        b=md([f"métrica (Intel, driver {drv}; sysfs/fdinfo/RAPL, amostragem a cada "+P.get("MON_INTERVAL","1")+" s)","valor"],tbl)
        pm=mx(g(smp,"fa"))
        b+=("\n**Boost:** "+("n/d" if (pm!=pm or maxclk!=maxclk) else (f"clock máximo observado {pm:.0f} MHz vs máximo do dispositivo {maxclk:.0f} MHz ({100*pm/maxclk:.0f}%) - "+("atingiu o boost." if pm>=0.95*maxclk else "não atingiu o clock máximo (limite térmico/TDP compartilhado com a CPU ou kernel curto)."))) +"\n")
        hint=[]
        if not any(ok(r["sm"]) for r in smp): hint.append("utilização n/d: fdinfo de engines exige kernel >= 5.19 (i915) ou >= 6.11 (xe) e o processo `programa_opencl` visível em /proc")
        if not any(ok(r["pkg"]) for r in smp): hint.append("potência n/d: o RAPL (`energy_uj`) exige root; use `sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj` (vale até o reboot), execute o monitor com sudo ou instale `intel_gpu_top` (igt-gpu-tools)")
        if hint: b+="\n> "+"; ".join(hint)+".\n"
        b+=(f"\nExecução monitorada: {P.get('MON_REPEAT')} execuções consecutivas, {P.get('MON_ITER')} iterações. "
            "Em GPUs Intel não há `nvidia-smi` nem Nsight Compute; o tempo de kernel vem dos eventos OpenCL e a telemetria de sysfs (frequência), fdinfo DRM (utilização **do processo**, não do sistema), RAPL (energia; a iGPU compartilha o pacote com a CPU) e, se disponível, `intel_gpu_top`. "
            "Arquivos: `11_monitoramento/intel_dmon.txt`, `intel_antes/durante/depois.txt`, `intel_gpu_top.csv`.\n")
        save("11_monitoramento","Monitoramento da GPU (3.8 / roteiro 11)",b); return
    if os.path.exists(d+"/amdgpu_dmon.txt"):
        cols=None; rows=[]
        for l in read(d+"/amdgpu_dmon.txt").splitlines():
            if l.startswith("#"):
                cols=l[1:].split(); continue
            v=l.split()
            if cols and len(v)==len(cols):
                try: rows.append({c:(float(x) if x!="-" else NAN) for c,x in zip(cols,v)})
                except ValueError: pass
        if not rows: return
        act=[r for r in rows if r.get("sm",0)==r.get("sm",0) and r.get("sm",0)>0] or rows
        g=lambda s,k:[r.get(k,NAN) for r in s]
        mx=lambda x:max([v for v in x if v==v],default=NAN)
        msclk=read(d+"/amdgpu_max_sclk.txt").strip()
        maxclk=float(msclk) if msclk.replace(".","",1).isdigit() else NAN
        dur=read(d+"/amdgpu_durante.txt")
        def kvb(txt,key):
            m=re.search(rf"^{key}=(\d+)",txt,re.M)
            return float(m[1])/1048576.0 if m else NAN
        vu,vt=kvb(dur,"vram_used_bytes"),kvb(dur,"vram_total_bytes")
        gu,gt=kvb(dur,"gtt_used_bytes"),kvb(dur,"gtt_total_bytes")
        tbl=[["amostras (total / com GPU ativa sm>0)",f"{len(rows)} / {len([r for r in rows if r.get('sm',0)==r.get('sm',0) and r.get('sm',0)>0])}"],
             ["utilização média da GPU - gpu_busy_percent (%) (amostras ativas)",fmt(mean(g(act,'sm')),1)],
             ["potência média / máxima (W)",f"{fmt(mean(g(act,'pwr')),2)} / {fmt(mx(g(rows,'pwr')),2)}"],
             ["clock gráfico sclk médio / máximo (MHz)",f"{fmt(mean(g(act,'pclk')),0)} / {fmt(mx(g(rows,'pclk')),0)}"],
             ["clock de memória mclk médio / máximo (MHz)",f"{fmt(mean(g(act,'mclk')),0)} / {fmt(mx(g(rows,'mclk')),0)}"],
             ["temperatura máxima (°C)",fmt(mx(g(rows,'gtemp')),1)],
             ["VRAM reservada usada (MiB) média / máxima",f"{fmt(mean(g(act,'vram_mib')),1)} / {fmt(mx(g(rows,'vram_mib')),1)}"],
             ["GTT / memória compartilhada usada (MiB) média / máxima",f"{fmt(mean(g(act,'gtt_mib')),1)} / {fmt(mx(g(rows,'gtt_mib')),1)}"],
             ["snapshot VRAM durante execução",f"{vu:.1f} MiB / {vt:.1f} MiB" if (vu==vu and vt==vt) else "n/d"],
             ["snapshot GTT durante execução",f"{gu:.1f} MiB / {gt:.1f} MiB" if (gu==gu and gt==gt) else "n/d"],
             ["clock gráfico máximo do dispositivo (MHz)",fmt(maxclk,0)]]
        b=md(["métrica (amdgpu sysfs, amostragem a cada "+P.get("MON_INTERVAL","1")+" s)","valor"],tbl)
        pm=mx(g(rows,"pclk"))
        b+=("\n**Boost:** "+("n/d" if (pm!=pm or maxclk!=maxclk) else (f"clock máximo observado {pm:.0f} MHz vs máximo do dispositivo {maxclk:.0f} MHz ({100*pm/maxclk:.0f}%) - "+("atingiu o boost." if pm>=0.95*maxclk else "não atingiu o clock máximo (limite térmico/TDP da APU ou kernel curto).")))+"\n")
        b+=(f"\nExecução monitorada: {P.get('MON_REPEAT')} execuções consecutivas, {P.get('MON_ITER')} iterações. "
            "Em GPUs AMD rodando sobre Mesa/Rusticl, `nvidia-smi` e Nsight Compute não se aplicam; o profiling de tempo usa eventos OpenCL (`clGetEventProfilingInfo`) e a telemetria usa `amdgpu` sysfs (`11_monitoramento/amdgpu_dmon.txt`, `amdgpu_antes/durante/depois.txt`).\n")
        save("11_monitoramento","Monitoramento da GPU (3.8 / roteiro 11)",b); return
    if os.path.exists(d+"/indisponivel.txt"):
        save("11_monitoramento","Monitoramento da GPU (3.8 / roteiro 11)",md(["item","resultado"],[["monitoramento","n/d"],["motivo",read(d+"/indisponivel.txt").strip()]])+
             "\n`clinfo` foi coletado na etapa `env`.\n"); return
    cols=None;rows=[]
    for l in read(d+"/dmon.txt").splitlines():
        if l.startswith("#"):
            t=l[1:].split()
            if "gpu" in t and ("sm" in t or "pwr" in t): cols=t
            continue
        v=l.split()
        if cols and len(v)==len(cols):
            try: rows.append({c:(float(x) if x!="-" else NAN) for c,x in zip(cols,v)})
            except ValueError: pass
    if not rows: return
    act=[r for r in rows if r.get("sm",0)>0] or rows
    g=lambda s,k:[r.get(k,NAN) for r in s]
    mx=lambda x:max([v for v in x if v==v],default=NAN)
    q=read(d+"/nvidia-smi_clock.txt"); m=re.search(r"Max Clocks\s+Graphics\s+:\s+(\d+)",q); maxclk=float(m[1]) if m else NAN
    ds=read(d+"/nvidia-smi_durante.txt"); mm=re.search(r"(\d+)MiB\s*/\s*(\d+)MiB",ds)
    tbl=[["amostras (total / com GPU ativa sm>0)",f"{len(rows)} / {len([r for r in rows if r.get('sm',0)>0])}"],
         ["utilização média da GPU - sm (%) (amostras ativas)",fmt(mean(g(act,'sm')),1)],["utilização média de memória - mem (%)",fmt(mean(g(act,'mem')),1)],
         ["potência média / máxima (W)",f"{fmt(mean(g(act,'pwr')),1)} / {fmt(mx(g(rows,'pwr')),1)}"],
         ["clock gráfico pclk médio / máximo (MHz)",f"{fmt(mean(g(act,'pclk')),0)} / {fmt(mx(g(rows,'pclk')),0)}"],
         ["clock de memória mclk médio / máximo (MHz)",f"{fmt(mean(g(act,'mclk')),0)} / {fmt(mx(g(rows,'mclk')),0)}"],
         ["temperatura máxima (°C)",fmt(mx(g(rows,'gtemp')),0)],
         ["memória usada (fb, MiB) média / máxima",f"{fmt(mean(g(act,'fb')),0)} / {fmt(mx(g(rows,'fb')),0)}"],
         ["memória em nvidia-smi durante a execução",f"{mm[1]} MiB / {mm[2]} MiB" if mm else "n/d"],
         ["clock gráfico máximo do dispositivo (MHz)",fmt(maxclk,0)]]
    b=md(["métrica (nvidia-smi dmon, amostragem a cada "+P.get("MON_INTERVAL","1")+" s)","valor"],tbl)
    pm=mx(g(rows,"pclk"))
    b+=("\n**Boost:** "+("n/d" if (pm!=pm or maxclk!=maxclk) else (f"clock máximo observado {pm:.0f} MHz vs máximo do dispositivo {maxclk:.0f} MHz ({100*pm/maxclk:.0f}%) - "+("atingiu o boost." if pm>=0.95*maxclk else "não atingiu o clock máximo (kernel curto, limite de potência/térmico ou clock ocioso)."))) +"\n")
    b+=(f"\nExecução monitorada: {P.get('MON_REPEAT')} execuções consecutivas, {P.get('MON_ITER')} iterações. Com amostragem de 1 s e kernels curtos, poucas amostras caem dentro do kernel: aumente `MON_ITER`/`MON_REPEAT`.\n"
        "Arquivos: `11_monitoramento/dmon.txt`, `nvidia-smi_antes/durante/depois.txt`.\n")
    save("11_monitoramento","Monitoramento da GPU (3.8 / roteiro 11)",b)

SECTIONS=[("00_ambiente","Ambiente (seção 8 / roteiro 2)","env"),("01_build","Compilação (3.1)","build"),("02_serial","Baseline C serial (3.1.1 / roteiro 1)","serial"),
 ("03_validacao","Validação contra o serial (3.1.2 / roteiro 4)","valid"),("04_medicao","Medição: eventos OpenCL e host (3.2.1 / 3.2.2 / roteiro 5)","measure"),
 ("05_time","Medição externa com /usr/bin/time -v (3.2.3)","time"),("06_localsize","Variação do local size (3.3 / roteiro 6)","localsize"),
 ("07_ocupacao","Ocupação teórica (3.4 / roteiro 7)","occupancy"),("08_otimizacoes","Otimizações de memória (3.5 / roteiro 8)","opt"),
 ("09_metricas","Métricas de desempenho (3.6 / roteiro 9)","metrics"),("10_comparacao","Comparação com trabalhos anteriores e crossover (3.7 / roteiro 10)","compare"),
 ("11_monitoramento","Monitoramento da GPU (3.8 / roteiro 11)","monitor")]
def readme():
    dev=any_dev(); s="# Resultados - Game of Life em OpenCL (TEC508/PGCC011, Trabalho 4)\n\n"
    s+=f"Gerado em {datetime.datetime.now():%Y-%m-%d %H:%M:%S}. Dispositivo: {dev['nome'] if dev else 'n/d'}.\n\n"
    s+="## Parâmetros\n\n"+md(["parâmetro","valor"],[[k,f"`{P.get(k,'')}`"] for k in ("W","H","ITER","REPS","SERIAL_REPS","LOCAL_LIST","LOCAL_DEFAULT","SWEEP_SIZES","SWEEP_ITER","OPS_PER_CELL")])
    s+="\n## Índice\n\n"+"".join(f"- {t}\n" for _,t,_ in SECTIONS)+"\n"
    for f,t,step in SECTIONS:
        p=f"{TAB}/{f}.md"
        s+=(read(p).rstrip()+"\n\n") if os.path.exists(p) else f"## {t}\n\n_Etapa não executada ainda: `./run_all.sh {step}`._\n\n"
    open(OUT+"/README.md","w").write(s); print("README.md gerado")

FN=dict(env=env,build=build,serial=serial,valid=valid,measure=measure,time=timex,localsize=localsize,occupancy=occupancy,opt=opt,metrics=metrics,compare=compare,monitor=monitor)
if __name__=="__main__":
    args=sys.argv[1:]
    if "all" in args: args=list(FN)
    for a in args:
        try: FN[a]()
        except Exception as e: print(f"[{a}] erro: {e!r}")
    readme()
PYEOF

# seções derivadas: refresh de metrics/compare quando os dados-fonte mudaram
has() { local x; for x in "${ANALYZE[@]:-}"; do [[ $x == "$1" ]] && return 0; done; return 1; }
if want tables || want all; then ANALYZE=(all)
else
  { has serial || has measure || has localsize; } && ! has metrics && ANALYZE+=(metrics)
  { has serial || has measure || has time || has compare; } && ! has compare && ANALYZE+=(compare)
fi
OUT="$OUT" python3 "$OUT/analyze.py" "${ANALYZE[@]:-}" > "$OUT/analise_stdout.txt" 2>&1
log "Tabelas: $OUT/tabelas/*.md | README geral: $OUT/README.md | CSV: $OUT/csv/"
log "FIM"
