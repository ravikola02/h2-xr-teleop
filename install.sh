#!/bin/bash
# Self-contained xr_teleoperate install: everything lives under ~/remote_teleop (delete the folder to remove it all).
set -ex
R=$HOME/remote_teleop
CONDA=$HOME/miniconda3/bin/conda
cd $R
[ -d xr_teleoperate ] || git clone https://github.com/unitreerobotics/xr_teleoperate.git
cd xr_teleoperate && git submodule update --init --depth 1 && git log -1 --format="xr_teleoperate %h %ci" && cd $R
[ -d unitree_sdk2_python ] || git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
[ -d env ] || $CONDA create -y -p $R/env python=3.10 pinocchio=3.1.0 numpy=1.26.4 libjpeg-turbo -c conda-forge
PIP="$R/env/bin/python -m pip"
$PIP install -e $R/xr_teleoperate/teleop/teleimager
$PIP install -e $R/xr_teleoperate/teleop/televuer
# dex-retargeting: CPU torch (PC2 has no NVIDIA GPU) and no pip 'pin' (keeps conda pinocchio with casadi)
$PIP install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
$PIP install "pytransform3d>=3.5.0" "nlopt>=2.6.1,<2.8.0" "trimesh>=4.4.0" "anytree>=2.12.0" "pyyaml>=6.0.0" "lxml>=5.2.2"
$PIP install --no-deps -e $R/xr_teleoperate/teleop/robot_control/dex-retargeting
$PIP install -r $R/xr_teleoperate/requirements.txt
$PIP install -e $R/unitree_sdk2_python
$PIP install "params-proto<3"   # vuer 0.0.60 needs params_proto.Flag (removed in 3.x)
echo INSTALL_DONE
