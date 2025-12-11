CONFIG="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_ubuntu.json"
python main.py buildfolders --jsonpath /home/ubuntu/mail/src/data/config/jsons/buildFolders/ubuntu_tokens_eng_8000.json --build False 
python main.py pretraining --config $CONFIG
python main.py training --config $CONFIG
python main.py testing --config $CONFIG
python main.py exportoonx --config $CONFIG 
unset TRAINC
unset TESTC
unset PRETRAINC
