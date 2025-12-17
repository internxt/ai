CONFIG="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_ubuntu_hf_token.json"
FILES="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_raw_es.json"
python main.py buildfolders --jsonpath $FILES --build False 
python main.py pretrain --config $CONFIG
python main.py train --config $CONFIG
python main.py test --config $CONFIG
python main.py exportonnx --config $CONFIG 
unset CONFIG
unset FILES
