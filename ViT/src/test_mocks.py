import os
import torch as to
import pandas as pd
import matplotlib.image

def RGBA_image_generator(batch: int,height:int ,width:int, r:int, g:int, b:int, alpha: int=255):
    assert batch>0
    assert height>0
    assert width>0
    assert alpha>0
    x = to.zeros([int(batch),4,int(height),int(width)])
    x[:,0] = r
    x[:,1] = g
    x[:,2] = b
    x[:,3] = alpha
    return x

def EMBEDDED_input_generator(batch:int, length:int, hidden:int,heads:int=1 ):
    assert batch>0
    assert length>0
    assert hidden>0
    assert heads>0
    if heads ==1 :
        x = to.rand([batch,length,hidden])*2-1
    if heads>1:
        x = to.rand([batch,heads,length,hidden])*2-1
    return x

def generate_RGB_gallery(root: str, name: str, nimages: int, classes :int, height:int, width: int):
    os.makedirs(root,exist_ok=True)
    colors = []
    for _ in range(classes):
        colors.append([to.randint(0,256,[1]),to.randint(0,256,[1]),to.randint(0,256,[1])])
    incla = to.randint(0,classes,[nimages])
    csv = []
    for i in range(nimages):
        clase = incla[i]
        rgbi = colors[clase]
        image = RGBA_image_generator(1,height,width,rgbi[0],rgbi[1],rgbi[2])[0]
        npimage = image.permute(1, 2, 0).numpy().astype("uint8")
        file = os.path.join(root,str(i)+".png")
        csv.append([file,clase.item()])
        matplotlib.image.imsave(file, npimage)
    datapd = pd.DataFrame(csv,columns=["path","label"])
    datapd.to_csv(os.path.join(root,name+".csv"))
