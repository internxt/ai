TRAINPATH=/home/ubuntu/mail/src/data/config/csv/spamMaps/ubuntu_train.csv
VALPATH=/home/ubuntu/mail/src/data/config/csv/spamMaps/ubuntu_val.csv 
TESTPATH=/home/ubuntu/mail/src/data/config/csv/spamMaps/ubuntu_test.csv 
MODE=transformer
NAMEPRE=ubuntupre
NAME=ubuntu
EPOCHS=20
EPOCHSPRE=2
NUMBERLAYERS=2
BATCHSPRE=20
BATCHS=110
NHEADS=4
DIMENSION=256
TEXTL=180
PRECHECKPOINT="/home/ubuntu/mail/src/data/pt_models/${NAMEPRE}_nl_${NUMBERLAYERS}_s_8000_d_${DIMENSION}_h_${NHEADS}_l_${TEXTL}.pt"
CHECKPOINT="/home/ubuntu/mail/src/data/pt_models/${NAME}_nl_${NUMBERLAYERS}_s_8000_d_${DIMENSION}_h_${NHEADS}_l_${TEXTL}.pt"
python mainhf.py buildfolders --jsonpath /home/ubuntu/mail/huggingFace/data/config/jsons/csv_tokens.json --build False 
python main.py pretraining --t $TRAINPATH --v $VALPATH --b $BATCHSPRE  --e $EPOCHSPRE --mode $MODEPRE --lr 1e-4 --n $NAMEPRE --nl $NUMBERLAYERS --l $TEXTL --d $DIMENSION --h $NHEADS
python main.py training --t $TRAINPATH --v $VALPATH --b $BATCHS  --e $EPOCHS --mode $MODE --lr 5e-5 --n $NAME --nl $NUMBERLAYERS --cpre $PRECHECKPOINT --l $TEXTL --d $DIMENSION --h $NHEADS
python main.py testing --z $TESTPATH --b $BATCHS --mode $MODE --nl $NUMBERLAYERS --c $CHECKPOINT --l $TEXTL --d $DIMENSION --h $NHEADS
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
