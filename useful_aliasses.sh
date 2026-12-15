# Série d'alias pratique pour sacado
# Pour facilement les utiliser sur son compte on peut soit ajouter la ligne suivante à son .bashrc / .zshrc / .profile
# source [CHEMIN ABSOLU VERS CE FICHIER]
# (sans les crochets), i.e.
# source /home/$USER/churroless_churro/useful_aliasses

set -efau

GPU_PARTITION=gpu

alias l="ls -lA --color=auto"
alias wgpu="squeue -ap ${GPU_PARTITION} | grep --color=always -E '${USER}|$'"
alias wwgpu="watch -d -cx bash -c $'squeue -ap gpu | grep --color=always -E \'${USER}|$\''"
alias my="myaccount && myreport && mydata"

interactive_job() {
  cores=$1
  time=$2
  srun -c ${cores:-1} -n 1 -N 1 --time=${time:-2:0:0} --pty /bin/bash
}

gpu() {
  cores=$1
  time=$2
  srun -c ${cores:-1} -G 1 -n 1 -N 1 -p ${GPU_PARTITION} --time=${time:-2:0:0} --pty /bin/bash
}

set +efau