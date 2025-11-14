PRETRAINC=""
TRAINC=""
TESTC=""
python mainhf.py buildfolders --jsonpath /home/ubuntu/mail/huggingFace/data/config/jsons/csv_tokens.json --build False 
python main.py pretraining --config $PRETRAINC
python main.py training --config $TRAINPC
python main.py testing --config $TESTC
unset TRAINPATH
unset VALPATH
unset TESTPATH
unset MODE
unset NAME
unset EPOCHS
unset CHECKPOINT
unset BATCHS
unset BATCHSPRE
unset PRECHECKPOINT
unset NAMEPRE
unset EPOCHSPRE
unset MODEPRE
unset NUMBERLAYERS
unset NHEADS
unset DIMENSION
