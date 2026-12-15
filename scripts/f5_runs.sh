# F5: main runs (sourced by the scripts/f5_*.sh drivers)
W=${WORK:?set WORK to the work dir}
SRAND=(2026-12-05-2157-xv-f-srand-jv3-s0 2026-12-05-2157-xv-f-srand-jv3-s1 2026-12-05-2158-xv-f-srand-jv3-s2
       2026-12-05-2158-xv-f-srand-jv3-s3 2026-12-05-2158-xv-f-srand-jv3-s4)
SCAMP=(2026-12-05-2159-xv-f-scamp-jv3-s0 2026-12-05-2159-xv-f-scamp-jv3-s1 2026-12-05-2159-xv-f-scamp-jv3-s2
       2026-12-06-0301-xv-f-scamp-jv3-s3 2026-12-06-0304-xv-f-scamp-jv3-s4)
RS=$W/runs/${SRAND[0]}
RC=$W/runs/${SCAMP[0]}
X0=$W/runs/2026-12-06-0437-xv-f-srand-x0-s0
# emb dir of prep dir $1 for run $2 (the prep run itself embeds into the prep dir)
embdir() { local p=$1 r=$2; if [[ $(${PY:-python3} -c "import json,sys;print(json.load(open(sys.argv[1]))['run'])" "$p/config.json") == "$W/runs/$r" ]]; then echo "$p"; else echo "$p/emb-$r"; fi; }
