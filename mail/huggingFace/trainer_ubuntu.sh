TRAINPATH=/home/ubuntu/mail/huggingFace/data/csvs/train_text.csv
VALPATH=/home/ubuntu/mail/huggingFace/data/csvs/val_text.csv 
TESTPATH=/home/ubuntu/mail/huggingFace/data/csvs/test_text.csv 
NAME=huggingface
EPOCHS=30
BATCHS=40
TEXTL=400
CHECKPOINT="/home/ubuntu/mail/huggingFace/data/pt_models/${NAME}.pt"
python mainhf.py training --t $TRAINPATH --v $VALPATH --b $BATCHS  --e $EPOCHS --lr 5e-5 --n $NAME --l $TEXTL 
python mainhf.py testing --z $TESTPATH --b $BATCHS  --c $CHECKPOINT --l $TEXTL
python mainhf.py exportonnx --c $CHECKPOINT --n $NAME --l $TEXTL 
unset TRAINPATH
unset VALPATH
unset TESTPATH
unset NAME
unset EPOCHS
unset CHECKPOINT
unset BATCHS

