#!/usr/bin/env bash
set -euo pipefail
cd /home/han.li/reproduce/LumiMotion-gtenv
R=/home/han.li/reproduce; W=$R/output/1228-04-LH-hotdog-V2-大灯-角半径10度/still; F=$W/moving; O=$F/directions_ORACLE
D=/mnt/workspace/users/han.li/lumimotion/data/LH-data/static; G=$D/LH-S-EL-DL-V3-hotdog-V2-orbit3x-r10
export EVAL_ARGS="--raw-data $D/LH-S-EL-DL-V3-hotdog-V2 --source $(ls -d $R/output/1214-30-*/eval_test15_source) --b00-model $F/stage1/model_mlp"
A=$R/output/1229-03-LH-hotdog-V2-大灯-着色用真值环境光-ORACLE/GTenv_ORACLE
B=$R/output/1229-04-LH-hotdog-V2-大灯-着色用真值环境光和真值法线-ORACLE/GTnormal_GTenv_ORACLE
run(){ local gpu=$1 out=$2 s=$3 tag=$4; shift 4
  setsid nohup bash tools/run_stage3.sh $gpu configs/hotdog_moving_light.yaml $out/seed$s hotdog_v2 arm_role=oracle_light source_path=$F/assets/train_source stage1_model_path=$F/stage1/model_mlp pbr_mixed_lights_path=$O/train_directions.json init_test_directions=$O/test_directions.json joint_init_npz= joint_tag= sun_angular_radius_deg=10 oracle_env_dir=$G "$@" r17_tag=$tag seed=$s > /dev/null 2>&1 < /dev/null & }
run 0 $A 0 1229-03; run 1 $A 1 1229-03
run 2 $B 0 1229-04 oracle_normal_dir=$G; run 3 $B 1 1229-04 oracle_normal_dir=$G
