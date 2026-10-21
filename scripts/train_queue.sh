#!/usr/bin/env bash
# Fila de treino em partes, com pausa entre elas para a máquina esfriar.
#
#   bash scripts/train_queue.sh            # roda (ou continua) as runs de RUNS
#   touch outputs/STOP                     # para ao fim da época atual, retomável
#
# Cada parte treina CHUNK épocas e sai; a próxima continua do last.pt. Rodar o script
# de novo continua de onde parou (runs já terminadas só são reavaliadas se faltar
# o test_metrics.json). Se o log ficar STALL_S sem mudar, o kernel provavelmente
# travou: a fila para e é preciso reiniciar o PC antes de rodar de novo.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CHUNK=${CHUNK:-5}         # épocas por parte (~15-20 min)
COOLDOWN=${COOLDOWN:-300} # segundos de pausa entre partes
STALL_S=900
PAUSED=3
QLOG=outputs/queue.log

RUNS=(
  "det-core --train zerowaste sortwaste"
  "det-all --train zerowaste sortwaste warp taco"
)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$QLOG"; }

run_part() {  # devolve o código de saída do treino; 124 se travou
  local name=$1; shift
  local tlog=outputs/$name.log
  $PY -m src.train --nome "$name" "$@" --resume --chunk "$CHUNK" >> "$tlog" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    if (( $(date +%s) - $(stat -c %Y "$tlog") > STALL_S )); then
      pkill -9 -P $pid; kill -9 $pid
      return 124
    fi
  done
  wait $pid
}

rm -f outputs/STOP
for spec in "${RUNS[@]}"; do
  read -r name args <<< "$spec"
  if [[ -f outputs/runs/$name/test_metrics.json ]]; then
    log "$name já terminou"; continue
  fi
  while true; do
    log "$name: parte de $CHUNK épocas"
    run_part "$name" $args; rc=$?
    if (( rc == 0 )); then log "$name terminou"; break; fi
    if (( rc == 124 )); then log "$name TRAVOU (kernel?). Reinicie o PC e rode a fila de novo."; exit 1; fi
    if (( rc != PAUSED )); then log "$name falhou (código $rc), ver outputs/$name.log"; exit 1; fi
    if [[ -f outputs/STOP ]]; then log "STOP: pausado, rode a fila de novo para continuar"; exit 0; fi
    log "$name: pausa de ${COOLDOWN}s"
    sleep "$COOLDOWN"
    [[ -f outputs/STOP ]] && { log "STOP: pausado, rode a fila de novo para continuar"; exit 0; }
  done
done
log "fila concluída"
