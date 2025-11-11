import os
import torch as to
import pandas as pd
import matplotlib.image

def RGBA_image_generator(batch: int,height:int ,width:int,
                         r:int, g:int, b:int, alpha: int=255) -> to.Tensor:
    """ Creates synthetic images 

    Args:
        batch (int): number of images
        height (int): height or number of rows
        width (int): width or number of columns
        r (int): red value
        g (int): green value
        b (int): blue value
        alpha (int, optional): alpha value. Defaults to 255.

    Returns:
        to.Tensor: output tensor with the images
    """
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

def EMBEDDED_input_generator(batch:int, length:int, hidden:int, heads:int=1 ) -> to.Tensor:
    """ Created embedded inputs for testing

    Args:
        batch (int): Number of embedded images
        length (int): Length of the embeeding 
        hidden (int): Hidden dimension
        heads (int, optional): Number of heads. Defaults to 1.

    Returns:
        to.Tensor: Embedded tensors
    """
    assert batch>0
    assert length>0
    assert hidden>0
    assert heads>0
    x = to.rand([batch,length,hidden])
    if heads ==1 :
        x = to.rand([batch,length,hidden])*2-1
    if heads>1:
        x = to.rand([batch,heads,length,hidden])*2-1
    return x

def generate_RGB_gallery(root: str, name: str, nimages: int, classes :int, height:int, width: int):
    """Creates a folder full of images with different classes and a csv with the paths and labels

    Args:
        root (str): where the figures will be saved
        name (str): name of the csv with columns "path", "label"
        nimages (int): number of images
        classes (int): number of classes or labels
        height (int): height of images
        width (int): width of images
    """
    try:
        os.makedirs(root,exist_ok=False)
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
    except Exception as e:
        return e

generate_RGB_gallery("data/images","test_dataloader",10000,5,128,256)
