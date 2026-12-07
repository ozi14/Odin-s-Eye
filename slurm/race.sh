# Sourced at the top of a job: the first job of a race to START wins and cancels its siblings.
# RACE_DIR is set by submit_race.sh; jobs submitted directly with sbatch skip this.
if [[ -n "${RACE_DIR:-}" ]]; then
  if mkdir "$RACE_DIR/winner" 2>/dev/null; then           # mkdir is atomic: exactly one winner
    echo "$SLURM_JOB_ID" > "$RACE_DIR/winner/job"
    for _ in $(seq 60); do [[ -s $RACE_DIR/jobs ]] && break; sleep 1; done
    if [[ ! -s $RACE_DIR/jobs ]]; then
      echo "race submission did not finish; refusing to run" >&2
      exit 1
    fi
    for j in $(cat "$RACE_DIR/jobs" 2>/dev/null); do
      if [[ $j != "$SLURM_JOB_ID" ]]; then
        if scancel "$j" 2>/dev/null; then
          echo "race won; cancelled sibling $j"
        else
          echo "race won; could not cancel sibling $j (it may have exited)" >&2
        fi
      fi
    done
  else
    echo "job $SLURM_JOB_ID: sibling $(cat "$RACE_DIR/winner/job" 2>/dev/null) already started; exiting"
    exit 0
  fi
fi
# This file is sourced under set -e. A one-job race must not return a failed comparison.
true
