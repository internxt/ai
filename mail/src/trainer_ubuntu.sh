FILES1="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_raw.json"
FILES2="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_tk.json"
FILES3="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_raw_es.json"
FILES4="/home/ubuntu/mail/src/data/config/jsons/buildFolders/build_ubuntu_tk_es.json"

CONFIG1="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_01.json"
CONFIG2="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_02.json"
CONFIG3="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_03.json"
CONFIG4="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_04.json"
CONFIG5="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_05.json"
CONFIG6="/home/ubuntu/mail/src/data/config/jsons/mainConfig/config_070126_06.json"
poetry run cli buildfolders --jsonpath $FILES --build False
poetry run cli buildfolders --jsonpath $FILES2 --build False
poetry run cli buildfolders --jsonpath $FILES3 --build False
poetry run cli buildfolders --jsonpath $FILES4 --build False

poetry run cli pretrain --config $CONFIG1
poetry run cli train --config $CONFIG1
poetry run cli test --config $CONFIG1
poetry run cli exportonnx --config $CONFIG1

poetry run cli pretrain --config $CONFIG2
poetry run cli train --config $CONFIG2
poetry run cli test --config $CONFIG2
poetry run cli exportonnx --config $CONFIG2

poetry run cli pretrain --config $CONFIG3
poetry run cli train --config $CONFIG3
poetry run cli test --config $CONFIG3
poetry run cli exportonnx --config $CONFIG3

poetry run cli pretrain --config $CONFIG4
poetry run cli train --config $CONFIG4
poetry run cli test --config $CONFIG4
poetry run cli exportonnx --config $CONFIG4

poetry run cli pretrain --config $CONFIG5
poetry run cli train --config $CONFIG5
poetry run cli test --config $CONFIG5
poetry run cli exportonnx --config $CONFIG5

poetry run cli pretrain --config $CONFIG6
poetry run cli train --config $CONFIG6
poetry run cli test --config $CONFIG6
poetry run cli exportonnx --config $CONFIG6

unset CONFIG1
unset CONFIG2
unset CONFIG3
unset CONFIG4
unset CONFIG5
unset CONFIG6

unset FILES1
unset FILES2
