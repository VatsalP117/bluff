#!/bin/zsh
# Runs work on an existing Colab session (default name: bluff). Jobs are detached, so a dropped connection is harmless.
#   colab_job.sh setup              upload the committed code and build the solver
#   colab_job.sh start JOB 'CMD'    start CMD in the background, logging to runs/JOB.out
#   colab_job.sh wait JOB [SECS]    wait for JOB to finish, then print the end of its log (exit 75 if still running)
#   colab_job.sh tail JOB           print the end of the log now
#   colab_job.sh pull RUN           download runs/RUN to the local runs folder
# Get a session with ../mantis/scripts/colab_poll_and_train.py --acquire-only -s bluff. Finish with: colab stop -s bluff
set -e
cd "${0:h}/.."
S=${BLUFF_SESSION:-bluff}
py() { print -r -- "$1" | colab exec -s $S --timeout ${2:-60} 2>/dev/null | { grep -v "^\[colab\]" || true } | sed "/^$/d"; }
sh_() { py "import subprocess;print(subprocess.run(['bash','-c',$(python3 -c 'import sys;print(repr(sys.argv[1]))' "$1")],capture_output=True,text=True,cwd='/content/bluff').stdout,flush=True)" ${2:-60}; }
case $1 in
  setup)
    git archive --format=tar.gz -o runs/bluff.tgz HEAD
    colab upload -s $S runs/bluff.tgz /content/bluff.tgz
    py "import subprocess;print(subprocess.run('mkdir -p /content/bluff/runs && cd /content/bluff && tar xzf ../bluff.tgz && rm -rf solver/bin && make solver/bin/solve 2>&1 | tail -2; python -c \"import torch,sklearn;print(torch.__version__,torch.cuda.get_device_name())\"; nproc',shell=True,capture_output=True,text=True).stdout)" 180 ;;
  start) sh_ "rm -f runs/$2.exit; nohup setsid bash -c '($3); echo \$? > runs/$2.exit' > runs/$2.out 2>&1 < /dev/null & echo started $2" ;;
  tail) sh_ "tail -${3:-12} runs/$2.out; cat runs/$2.exit 2>/dev/null | sed 's/^/exit /'" ;;
  wait)
    end=$((SECONDS + ${3:-6000}))
    until sh_ "cat runs/$2.exit 2>/dev/null | sed 's/^/exit /'" | grep -q '^exit'; do
      (( SECONDS > end )) && { "$0" tail $2; exit 75 }
      sleep 20
    done
    "$0" tail $2 40 ;;
  pull)
    sh_ "tar czf /content/$2.tgz -C runs $2"
    colab download -s $S /content/$2.tgz runs/$2.tgz && tar xzf runs/$2.tgz -C runs && rm runs/$2.tgz && ls -la runs/$2 ;;
esac
