#!/bin/bash
# Production v2: top-pT reweighted ttbar (vvv.weights, default sqrt_product) and the BDTs of
# configs/training/baseline_v2.json (b-tag inputs: the UParT b-vs-all counts nScoutingPFJetRecluster2_bvsall_loose/
# medium instead of the legacy btag_loose/medium), from the metadata to the combine fits. Not run by default by
# anything: start it in a session without a GPU (the training goes to the AF Ray cluster), with the Dask Gateway
# cluster of the README (pixi_project = the /work mirror, X509_USER_PROXY and X509_CERT_DIR in its env) running:
#
#   nohup bash scripts/production_v2.sh > /work/users/$USER/vvv/logs/production_v2.log 2>&1 &
#   STEPS="f g" bash scripts/production_v2.sh ...      # a subset (in the order a..i whatever the order given)
#   FORCE=1 STEPS=h bash scripts/production_v2.sh ...  # redo a step that is marked done
#
# Steps (a step that finishes writes $LOG/<step>.done and is skipped on a rerun; inside a step every unit (sample,
# batch, category, fold) is resumable, so a rerun of an interrupted step continues where it stopped):
#   a  metadata (sums of weights, pileup, and now the top-pT normalisation) of ttbar_had/semilep/2l2nu  ~1-3 h
#   b  training skims, nominal, prescaled (configs/skim_prescales.json: the budgets are those of baseline.json),
#      staged on /work and drained to ${VVV_DEPOT}/skims_v2, then --dedup and --check                    ~1 day
#   c  training on Ray (scripts/submit_training.py configs/training/baseline_v2.json), waits for the job and
#      resubmits (resumes) until all 5 x 5 folds exist                                          ~6-24 h (T4s)
#   d  MC fit-region skims with the out-of-fold v2 scores -> ${VVV_DEPOT}/skims_mc_fit_v2         ~18 h
#   e  data_2024 fit-region skim with the v2 scores and the new feature columns -> ${VVV_DEPOT}/skims_data_v2
#      (the 22 files of data/filelists/data_2024.excluded.json are dropped by vvv run, as before)  ~1 day
#   f  SR optimisation with the baseline SR configs (configs/signal_regions/<c>.json, deterministic, --cells),
#      boosted2_unresolved last (cells mode peaks at ~67 GB RSS)                                 ~40 min
#   g  reference transfer factors of the step-f SR boxes loosened x2, x3 (unresolved: x2 only, as the baseline),
#      SR configs with those TFs (${VVV_WORK}/sr/baseline_v2_configs) and the re-optimisation of the ABCD
#      categories -> the final SRs ${VVV_WORK}/sr/baseline_v2/<c>/signal_region.csv (1lep/2lep: step f)  ~1.5 h
#   h  histogram pass with the v2 models and SRs (jet variations, pileup, theory, toppt) of all MC, one pickle per
#      sample; data_2024 into its own directory; make_syst_yields (six combine.C files + toppt_syst_yields.json);
#      estimate_qcd.py --hists (Asimov inputs at 255.8 fb^-1; and with --data-skim-dir, MC at the data lumi) ~3 days
#   i  combine fits: scripts/fitcheck_massfit.py configs/fitcheck/$TAG.json (combine.C, all nuisances but
#      toppt, which combine.C does not know), then the Python datacard writer on the same combine.json plus
#      toppt_syst_json (scripts/write_datacards.py --run)                                         ~1-2 h
#
# Dask workers keep the vvv modules they imported: every mirror sync (scripts/sync_work_mirror.sh) is followed by a
# worker restart. The mirror is synced only at the start of a Dask step, and only when HEAD (or the working tree)
# changed since the last sync, never while a step is running.
set -uo pipefail
REPO=/depot/cms/private/users/schul105/VVV/analysis/coffea
cd $REPO
U=${NB_USER:-$USER}
V=${VVV_WORK:-/work/users/$U/vvv}
DEP=${VVV_DEPOT:-/depot/cms/users/$U/VVV}
LEGACY=${VVV_LEGACY:-$REPO/../CMSSW_16_1_0_pre4/src/ScoutingVVVTools}
# VER (default v3; v2 as VER=v2) names the skims, models and SR configs of steps b-g (configs/training/baseline_$VER.json);
# TAG (default baseline_$VER) names the outputs of steps g-i (final SRs, histograms, syst, QCD inputs, fits, log),
# e.g. TAG=baseline_v2_relsyst STEPS="h i" for SRs re-optimised elsewhere ($V/sr/$TAG), with
# configs/fitcheck/$TAG.json; training, models and skims are shared.
VER=${VER:-v3}                               # production version (default v3): skims, models, SR configs, log
TAG=${TAG:-baseline_$VER}
SKIM_VER=${SKIM_VER:-$VER}                   # training skims of steps b-c (v4: SKIM_VER=v3, only new samples skimmed)
DATA_SAMPLE=${DATA_SAMPLE:-data_2024}        # data of steps e and h (v4: 2024G_UParT_v6, the _v6 half that exists)
LOG=$V/logs/production_${TAG#baseline_}; mkdir -p $LOG
export X509_USER_PROXY=/work/users/$U/x509up OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
GPY=/work/pixi/global/.pixi/envs/default/bin/python

TCFG=configs/training/baseline_${VER}.json
M=$V/models/baseline_${VER}                      # = output_dir of $TCFG
ST=$V/stage                                  # staging of the skims on /work (drained to /depot)
SR0=$V/sr/baseline_${VER}_it0                    # step f: SRs with the baseline SR configs
SRC=$V/sr/baseline_${VER}_configs                # step g: SR configs with the v2 reference TFs
SR=$V/sr/$TAG                                # final SRs
H=$V/hists/${TAG}_syst; HD=$V/hists/${TAG}_data
SYST=$V/syst/$TAG; Q=$V/qcd_est
CATS="boosted3 boosted2_resolved boosted2_unresolved boosted2_leptonic_1lep boosted2_leptonic_2lep"
ABCD="boosted3 boosted2_resolved boosted2_unresolved"
TTBAR="ttbar_had ttbar_semilep ttbar_2l2nu"
NWORKERS=${NWORKERS:-75}                     # Dask workers of a cluster the driver creates
NPAR=${NPAR:-6}                              # samples processed at once on the gateway
STEPS=${STEPS:-a b c d e f g h i}
FORCE=${FORCE:-0}
MODEL_ARGS=$(for c in $CATS; do echo --model-dir $c=$M; done)
TRAIN_SAMPLES=$(python3 -c "import json; print(' '.join(s for v in json.load(open('$TCFG'))['class_groups'].values() for s in v))")
MC_SAMPLES=$(ls metadata/*.json | xargs -n1 basename | sed 's/\.json$//')  # every MC sample (as mc_score_skim.sh)

log() { echo "$(date -u +%m-%d_%H:%M) $*"; }
die() { log "STOP: $*"; exit 1; }
want() { [[ " $STEPS " == *" $1 "* ]] && { [ "$FORCE" = 1 ] || [ ! -f $LOG/$1.done ]; }; }
done_step() { date -u > $LOG/$1.done; log "step $1 done"; }

check_proxy() {  # a long Dask step needs the proxy for its whole length (X509_USER_PROXY must be on /work)
  voms-proxy-info -file $X509_USER_PROXY -exists -valid ${1:-48}:00 > /dev/null 2>&1 ||
    die "VOMS proxy $X509_USER_PROXY missing or valid < ${1:-48} h: voms-proxy-init -voms cms -valid 192:00"; }

ensure_cluster() {  # an idle cluster is removed (e.g. while Ray trains): create ours if the user has none
  mkdir $LOG/.cluster_lock 2>/dev/null || return 0   # one creator at a time (parallel run_* subshells)
  timeout 600 pixi run python - <<PY > $LOG/ensure_cluster.log 2>&1 && log "no Dask cluster: created one ($NWORKERS workers)"
import os
import sys
from dask_gateway import Gateway
g = Gateway()
if g.list_clusters():
    sys.exit(1)
o = g.cluster_options()
o.pixi_project = "$V/code"; o.worker_cores = 1; o.worker_memory = 8
# the gateway requires the environment (PATH among it); workers inherit none of the session's
o.env = {**os.environ, "X509_USER_PROXY": "$X509_USER_PROXY",
         "X509_CERT_DIR": "/cvmfs/cms.cern.ch/grid/etc/grid-security/certificates"}
g.new_cluster(o, shutdown_on_close=False).scale($NWORKERS)
PY
  rmdir $LOG/.cluster_lock; }
gateway_wait() {  # facility outages: wait instead of failing every sample; no cluster at all: create one
  until timeout 120 pixi run python -c "from vvv.cli import _gateway_client; _gateway_client().scheduler_info()" \
        > /dev/null 2>&1; do ensure_cluster; log "gateway unreachable, waiting"; sleep 600; done; }

sync_mirror() {  # at the start of a Dask step only; then restart the workers so they import the synced code
  local rev synced=0; rev=$(git rev-parse HEAD)$(git status --porcelain --untracked-files=no | sha1sum | cut -c1-8)
  if [ "$(cat $LOG/mirror.rev 2>/dev/null)" != "$rev" ]; then
    log "syncing the /work mirror ($rev)"
    bash scripts/sync_work_mirror.sh || die "mirror sync failed"
    echo $rev > $LOG/mirror.rev; synced=1
  fi
  gateway_wait
  # Client.restart waits for every nanny; some take longer than its default 120 s to shut down, so retry with a
  # longer timeout, without waiting for all workers to come back
  local i
  for i in 1 2 3; do
    pixi run python -c "from vvv.cli import _gateway_client; _gateway_client().restart(timeout=600, wait_for_workers=False)" \
      > $LOG/restart.log 2>&1 && { log "workers restarted"; return; }
    log "worker restart attempt $i failed: $(grep -oE 'TimeoutError.*' $LOG/restart.log | cut -c1-120)"; sleep 120
  done
  # an incomplete restart only matters if the mirror changed: then a worker could still hold the old code
  [ $synced = 1 ] && die "worker restart failed after a mirror sync"
  log "WARN: worker restart incomplete; the mirror is unchanged, so no worker can hold stale code: continuing"; }

drain_start() {  # SRC DEST NAME: background drain loop of a staging area onto /depot (sets DRAIN = its PID)
  mkdir -p $1; rm -f $1/STOP
  pixi run python scripts/drain_skims.py $1 $2 --loop 1200 > $LOG/drain_$3.log 2>&1 &
  DRAIN=$!; }

drain_finish() {  # SRC DEST PID [CHECK_ARGS]: stop the loop (it drains once more), then dedup and the row/duplicate check
  touch $1/STOP; wait $3
  pixi run python scripts/drain_skims.py $1 $2 --dedup || return 1
  pixi run python scripts/drain_skims.py $1 $2 --check ${4:-}; }

qcd_est_cfg() {  # CATEGORY: configs/qcd_est/<category>.json if the repository overrides it, else the legacy point's
  if [ -f configs/qcd_est/$1.json ]; then echo configs/qcd_est/$1.json; return; fi
  local point; point=$(python3 -c "import json;print(json.load(open('configs/signal_regions/$1.json'))['legacy_point'])")
  echo $LEGACY/selections/BDT/study_boosted3/sr_granularity/$point/qcd_est.json; }

skim_missing() {  # DIR SAMPLES...: samples without DIR/<s>/_DONE.json
  local d=$1; shift; for s in "$@"; do [ -f $d/$s/_DONE.json ] || echo $s; done; }

largest_first() { for s in "$@"; do echo "$(python3 -c "import json;print(len(json.load(open('data/filelists/$s.json'))['files']))") $s"; done |
  sort -rn | awk '{print $2}'; }

# ---------------------------------------------------------------- a: ttbar metadata with the top-pT sums
if want a; then
  check_proxy 12; sync_mirror
  for pass in 1 2 3; do
    for s in $TTBAR; do
      python3 -c "import json,sys; sys.exit(0 if 'top_pt' in json.load(open('metadata/$s.json')) else 1)" && continue
      log "metadata $s (pass $pass)"
      pixi run vvv metadata $s --gateway --overwrite 2>&1 | grep -v "━" | tail -3
    done
  done
  for s in $TTBAR; do
    python3 -c "
import json; d = json.load(open('metadata/$s.json')); t = d['top_pt']
print('$s', d['n_events'], 'events; top-pT <w>', t and t['mean']['sqrt_product']['w'], 'with tops', t and t['n_with_tops'])
assert t is not None and t['n_events'] == d['n_events'], 'top-pT sums incomplete'" || die "metadata $s incomplete"
  done
  log "commit metadata/ttbar_*.json (tracked) after this step"
  done_step a
fi

# ---------------------------------------------------------------- b: training skims (prescaled, nominal)
if want b; then
  check_proxy 48; sync_mirror
  S=$ST/skims_${SKIM_VER}; D=$DEP/skims_${SKIM_VER}; mkdir -p $D $V/hists/skims_${SKIM_VER}
  drain_start $S $D train
  run_skim() { s=$1; [ -f $S/$s/_DONE.json ] && return 0; gateway_wait
    log "start $s"
    pixi run vvv run $s --gateway --skim-dir $S --skim-prescale configs/skim_prescales.json --batch-files 500 \
        --output $V/hists/skims_${SKIM_VER} > $LOG/b_$s.log 2>&1 || log "FAILED $s"
    log "end $s"; }
  export -f run_skim log gateway_wait ensure_cluster; export S V LOG NWORKERS SKIM_VER
  for pass in 1 2 3; do largest_first $TRAIN_SAMPLES | xargs -P $NPAR -I{} bash -c 'run_skim {}'; done
  missing=$(skim_missing $S $TRAIN_SAMPLES)
  [ -z "$missing" ] || die "training skims incomplete: $missing (drain loop left running: kill $DRAIN or rerun)"
  drain_finish $S $D $DRAIN --prescaled || die "drain --dedup/--check of skims_${SKIM_VER} failed"
  done_step b
fi

# ---------------------------------------------------------------- c: training on Ray
models_missing() { for c in $CATS; do for r in 0 1 2 3 4; do
  [ -f $M/$c/fold$r/${c}_model.json ] || echo $c/fold$r; done; done; }
if want c; then
  [ -z "$(skim_missing $DEP/skims_${SKIM_VER} $TRAIN_SAMPLES)" ] || die "step b first (skims_${SKIM_VER} incomplete)"
  for attempt in 1 2 3; do
    [ -z "$(models_missing)" ] && break
    # submissions are refused while no T4 is free: retry every 10 min; resubmitting resumes (finished folds skipped)
    until $GPY scripts/submit_training.py $TCFG --workers 8 > $LOG/c_submit.last 2>&1; do
      tail -1 $LOG/c_submit.last; sleep 600; done
    job=$(awk '/^submitted/{print $2}' $LOG/c_submit.last); log "training job $job (attempt $attempt)"
    while :; do
      status=$($GPY scripts/submit_training.py --status $job 2>/dev/null | tail -1)
      case "$status" in *SUCCEEDED*|*FAILED*|*STOPPED*) break;; esac
      sleep 900
    done
    log "job $job: $status"
    $GPY scripts/submit_training.py --logs $job > $LOG/c_job_$job.log 2>&1
  done
  missing=$(models_missing); [ -z "$missing" ] || die "models missing: $missing"
  done_step c
fi

# ---------------------------------------------------------------- d: MC fit-region skims with v2 scores
if want d; then
  [ -z "$(models_missing)" ] || die "step c first (models missing)"
  check_proxy 48; sync_mirror
  S=$ST/skims_mc_fit_${VER}; D=$DEP/skims_mc_fit_${VER}; mkdir -p $D $V/hists/mc_score_skim_${VER}
  drain_start $S $D mc_fit
  run_fit() { s=$1; [ -f $S/$s/_DONE.json ] && return 0; gateway_wait
    log "start $s"
    pixi run vvv run $s --gateway --skim-dir $S --skim-cut $TCFG $MODEL_ARGS --no-jet-variations --batch-files 500 \
        --output $V/hists/mc_score_skim_${VER} > $LOG/d_$s.log 2>&1 || log "FAILED $s"
    log "end $s"; }
  export -f run_fit log gateway_wait ensure_cluster; export S V LOG TCFG MODEL_ARGS NWORKERS
  for pass in 1 2 3; do largest_first $MC_SAMPLES | xargs -P $NPAR -I{} bash -c 'run_fit {}'; done
  missing=$(skim_missing $S $MC_SAMPLES)
  [ -z "$missing" ] || die "MC fit-region skims incomplete: $missing (drain loop left running: kill $DRAIN or rerun)"
  drain_finish $S $D $DRAIN || die "drain --dedup/--check of skims_mc_fit_${VER} failed"
  done_step d
fi

# ---------------------------------------------------------------- e: data_2024 fit-region skim with v2 scores
if want e; then
  [ -z "$(models_missing)" ] || die "step c first (models missing)"
  check_proxy 48; sync_mirror
  S=$ST/skims_data_${VER}; D=$DEP/skims_data_${VER}; mkdir -p $D
  drain_start $S $D data
  for i in 1 2 3; do
    [ -f $S/$DATA_SAMPLE/_DONE.json ] && break; gateway_wait
    pixi run vvv run $DATA_SAMPLE --gateway --skim-dir $S --skim-cut $TCFG $MODEL_ARGS --batch-files 500 \
        --output $V/hists/data_skim_${VER} 2>&1 | grep -v "━" > $LOG/e_$DATA_SAMPLE.$i.log
  done
  [ -f $S/$DATA_SAMPLE/_DONE.json ] || die "data skim incomplete (drain loop left running: kill $DRAIN or rerun)"
  [ $DATA_SAMPLE != data_2024 ] || python3 -c "
import json; d = json.load(open('$S/data_2024/_DONE.json')); n = len(d.get('excluded_files', []))
print('data_2024:', d['n_files'], 'files,', n, 'excluded'); assert n == 22, 'expected the 22 excluded files'" ||
    die "unexpected excluded files (data/filelists/data_2024.excluded.json changed?)"
  drain_finish $S $D $DRAIN || die "drain --dedup/--check of skims_data_${VER} failed"
  done_step e
fi

# ---------------------------------------------------------------- f: SR optimisation, baseline SR configs
optimise() {  # CONFIG CATEGORY OUTDIR
  pixi run python scripts/optimise_signal_regions.py $1 --skim-dir $DEP/skims_mc_fit_${VER} --training-config $TCFG \
      --category $2 --deterministic --cells --output-dir $3/$2 > $3/$2.log 2>&1
  local rc=$?; log "SR $2 -> $3: exit $rc $(grep -E 'Z_comb' $3/$2.log | tail -1)"; return $rc; }
if want f; then
  [ -f $LOG/d.done ] || die "step d first"
  mkdir -p $SR0
  for c in boosted2_leptonic_2lep boosted3 boosted2_leptonic_1lep boosted2_resolved boosted2_unresolved; do
    [ -f $SR0/$c/signal_region.csv ] && continue
    optimise configs/signal_regions/$c.json $c $SR0 || die "SR optimisation $c failed"
  done
  done_step f
fi

# ---------------------------------------------------------------- g: reference TFs and re-optimisation
if want g; then
  [ -f $LOG/f.done ] || die "step f first"
  mkdir -p $SRC $SR $V/sr/baseline_${VER}_reftf
  for c in $ABCD; do
    point=$(python3 -c "import json;print(json.load(open('configs/signal_regions/$c.json'))['legacy_point'])")
    out=$V/sr/baseline_${VER}_reftf/${c}_loosened.json
    # x2 and x3 loosening (unresolved: x3 usable since its TF_MC order 4, configs/qcd_est/boosted2_unresolved.json)
    loosen="2 3"
    [ -f $out ] || pixi run python scripts/reference_tf.py $(qcd_est_cfg $c) \
        --skim-dir $DEP/skims_mc_fit_${VER} --training-config $TCFG --category $c --output-dir $V/sr/baseline_${VER}_reftf \
        --sr-csv $SR0/$c/signal_region.csv --loosen $loosen 2>&1 | grep loosen
    [ -f $out ] || die "reference TFs of $c failed"
    # the baseline config with abcd_uncertainty.transfer_factors = the mean model TF over the loosening factors
    python3 - $c $out $SRC/$c.json <<'PY' || die "SR config $c"
import json, sys
import numpy as np
cat, loosened, dest = sys.argv[1:]
rows = next(iter(json.load(open(loosened)).values()))
tf = np.mean([r["tf_model"] for r in rows], axis=0)
spread = 0.5 * (np.max([r["tf_model"] for r in rows], axis=0) - np.min([r["tf_model"] for r in rows], axis=0))
cfg = json.load(open(f"configs/signal_regions/{cat}.json"))
old = cfg["abcd_uncertainty"]["transfer_factors"]
cfg["abcd_uncertainty"]["transfer_factors"] = [round(float(x), 3) for x in tf]
cfg["source"] = (f"reference transfer factors: mean of the mass-fit model TFs of the step-f SR boxes loosened "
                 f"x{tuple(r['factor'] for r in rows)} (scripts/reference_tf.py --loosen; half-spread "
                 f"{[round(float(x), 3) for x in spread]}), replacing the baseline {old}")
open(dest, "w").write(json.dumps(cfg, indent=1) + "\n")
print(f"{cat}: TFs {old} -> {cfg['abcd_uncertainty']['transfer_factors']} (half-spread {spread.round(3).tolist()})")
PY
  done
  for c in boosted2_leptonic_1lep boosted2_leptonic_2lep; do  # QCD from MC: no transfer factors, step-f SRs final
    [ -e $SR/$c ] || ln -s $SR0/$c $SR/$c; done
  for c in boosted3 boosted2_resolved boosted2_unresolved; do  # unresolved last (memory)
    [ -f $SR/$c/signal_region.csv ] && continue
    optimise $SRC/$c.json $c $SR || die "SR re-optimisation $c failed"
  done
  done_step g
fi

# ---------------------------------------------------------------- h: syst histograms, syst yields, QCD inputs
if want h; then
  [ -f $LOG/g.done ] || die "step g first"
  for c in $CATS; do [ -f $SR/$c/signal_region.csv ] || die "no final SR for $c"; done
  check_proxy 72; sync_mirror
  mkdir -p $H $HD
  ARGS=$(for c in $CATS; do echo --model-dir $c=$M --signal-regions $c=$SR/$c/signal_region.csv; done)
  run_hist() { s=$1; out=$H/$s.pkl; [ $s = $DATA_SAMPLE ] && out=$HD/$s.pkl  # data apart: estimate_qcd takes data
    [ -f $out ] && return 0; gateway_wait                                   # from --data-skim-dir, not from $H
    log "start $s"
    pixi run vvv run $s $ARGS --gateway --output $out > ${out%.pkl}.log 2>&1 || log "FAILED $s"
    log "end $s"; grep -iE "skipping bad file" ${out%.pkl}.log | head -2; }
  export -f run_hist log gateway_wait ensure_cluster; export H HD ARGS V LOG NWORKERS DATA_SAMPLE
  # data_2024 only once its skim is complete (step e): without it, the data parts below are deferred
  DATA=; [ -f $LOG/e.done ] && DATA=$DATA_SAMPLE || log "WARNING: step e not done: data histograms and data mass-fit inputs deferred"
  for pass in 1 2 3; do largest_first $TRAIN_SAMPLES $DATA | xargs -P $NPAR -I{} bash -c 'run_hist {}'; done
  missing=$(for s in $TRAIN_SAMPLES; do [ -f $H/$s.pkl ] || echo $s; done)
  [ -z "$missing" ] || die "histogram pass incomplete: $missing (downstream not run)"
  [ -f $HD/$DATA_SAMPLE.pkl ] || log "WARNING: no $DATA_SAMPLE histograms (not needed below: data comes from skims_data_${VER})"
  SRARGS=$(for c in $CATS; do echo --signal-regions $c=$SR/$c/signal_region.csv; done)
  pixi run python scripts/make_syst_yields.py $H $SRARGS --training-config $TCFG \
      --systs theory,pileup,jes,jer,jms,jmr,toppt --output-dir $SYST > $LOG/h_syst.log 2>&1 || die "make_syst_yields failed"
  for c in $CATS; do
    QE=$(qcd_est_cfg $c)
    # Asimov inputs (MC at 255.8 fb^-1), for the expected fits of step i
    [ -f $Q/${TAG}_hists/$c/qcd_abcd_yields.root ] || pixi run python scripts/estimate_qcd.py $QE --hists $H \
        --training-config $TCFG --category $c --signal-region-csv $SR/$c/signal_region.csv \
        --output-dir $Q/${TAG}_hists/$c --plots > $LOG/h_qcd_$c.log 2>&1 || die "estimate_qcd $c failed"
    # with the blinded data (MC at the data luminosity, the estimate_qcd default with data)
    [ -z "$DATA" ] || [ -f $Q/${TAG}_hists_data/$c/qcd_abcd_yields.root ] || pixi run python scripts/estimate_qcd.py $QE --hists $H \
        --data-skim-dir $DEP/skims_data_${VER} --data-sample $DATA_SAMPLE --training-config $TCFG --category $c \
        --signal-region-csv $SR/$c/signal_region.csv --output-dir $Q/${TAG}_hists_data/$c --plots \
        > $LOG/h_qcd_data_$c.log 2>&1 || die "estimate_qcd --data-skim-dir $c failed"
    log "qcd $c done"
  done
  done_step h
fi

# ---------------------------------------------------------------- i: combine fits
if want i; then
  [ -f $LOG/h.done ] || die "step h first"
  F=$V/fit/$TAG
  pixi run python scripts/fitcheck_massfit.py configs/fitcheck/$TAG.json --out $F \
      --steps build,combine,summary > $LOG/i_fitcheck.log 2>&1 || die "fitcheck failed"
  # + toppt: the combine.C configs of the "all" setup with toppt_syst_json, through the Python datacard writer
  for d in $F/runs/$TAG/all/*/; do
    scope=$(basename $d); out=$V/fit/${TAG}_toppt/$scope; mkdir -p $out
    [ -f $out/summary.json ] && continue
    python3 - $d/combine.json $out/combine.json $SYST/toppt_syst_yields.json <<'PY'
import json, sys
src, dest, toppt = sys.argv[1:]
cfg = json.load(open(src))
cfg["toppt_syst_json"] = toppt
cfg["output_dir"] = dest.rsplit("/", 1)[0]
open(dest, "w").write(json.dumps(cfg, indent=2))
PY
    pixi run python scripts/write_datacards.py $out/combine.json --run --jobs 4 > $out.log 2>&1 || log "FAILED toppt fit $scope"
  done
  cat $F/summary.md
  for s in $V/fit/${TAG}_toppt/*/summary.json; do log "toppt $(dirname $s | xargs basename): see $s"; done
  done_step i
fi
log "exit 0 (steps: $STEPS)"
