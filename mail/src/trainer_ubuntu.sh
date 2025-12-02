CONFIG="/home/esteban/Documentos/CDTI/code/ai/mail/src/data/config/jsons/pydantic/pretrain_my.json"
python main.py buildfolders --jsonpath /home/ubuntu//mail/src/data/config/jsons/buildFolders/csv_tokens.json --build False 
python main.py pretraining --config $CONFIG
python main.py training --config $CONFIG
python main.py testing --config $CONFIG
python main.py exportoonx --config $CONFIG 
unset TRAINC
unset TESTC
unset PRETRAINC