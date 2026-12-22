# Sourced by the evaluators after defining GPU_LIST and run_eval.
# Reap each worker on its own GPU before reusing that slot.
eval_slot=0
eval_failed=0
eval_pids=()
eval_labels=()

wait_for_eval() {
  local slot="$1"
  if [[ -n "${eval_pids[slot]:-}" ]]; then
    if ! wait "${eval_pids[slot]}"; then
      echo "Evaluation failed: ${eval_labels[slot]}" >&2
      eval_failed=1
    fi
    unset 'eval_pids[slot]'
  fi
}

launch_eval() {
  local gpu="${GPU_LIST[eval_slot]}"
  wait_for_eval "$eval_slot"
  run_eval "$@" "$gpu" &
  eval_pids[eval_slot]=$!
  eval_labels[eval_slot]="GPU=$gpu args=$*"
  eval_slot=$(( (eval_slot + 1) % NUM_GPUS ))
}

finish_evals() {
  local slot
  for slot in "${!eval_pids[@]}"; do
    wait_for_eval "$slot"
  done
  return "$eval_failed"
}
