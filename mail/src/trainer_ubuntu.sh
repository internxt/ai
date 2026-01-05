CONFIG="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_ubuntu_hf_token.json"
FILES="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_raw_es.json"
poetry run cli buildfolders --jsonpath $FILES --build False 
poetry run cli pretrain --config $CONFIG
poetry run cli train --config $CONFIG
poetry run cli test --config $CONFIG
poetry run cli exportonnx --config $CONFIG 
unset CONFIG
unset FILES
