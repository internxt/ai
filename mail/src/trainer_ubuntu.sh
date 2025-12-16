CONFIG="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_ubuntu.json"
python main.py buildfolders --jsonpath /home/ubuntu/mail/src/data/config/jsons/buildFolders/ubuntu_tokens_eng_8000.json --build False 
python main.py pretrain --config $CONFIG
python main.py train --config $CONFIG
python main.py test --config $CONFIG
python main.py exportonnx --config $CONFIG 
unset CONFIG
