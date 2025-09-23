#%%
import cv2
import torch as to

from utils import gamma_correction
from trainer import optimize_gamma
from bright_model import AutoGamma
from utils import load_model

def simulate_stream():
    """_summary_
    """
    fmodel = AutoGamma()
    load_model(fmodel,"/home/esteban/Documents/CDTI/Code/spam_detector/ai/meet/src/pt_models/full_VAE_2en3.pt")
    fmodel.eval()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        
    while True:
        ret, frame = cap.read()
        width  = frame.shape[0]
        height = frame.shape[1]
        toframe = to.Tensor(frame)
        toframe = toframe.permute(2,1,0)
        toframe = to.concat([toframe,255*to.ones([1,height,width])])
        toframe = toframe[None,:]
        compress, _ = fmodel.tran(toframe,validation=True)
        compress = (compress.detach().to("cpu").permute(0,3,2,1).numpy()[0]).astype("uint8")[:,:,:3]
        if not ret:
            print("Error: Can't receive frame")
            break
        cv2.imshow('Video Stream', frame)
        cv2.imshow("Enhanced Video Stream", compress)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

simulate_stream()
# %%
