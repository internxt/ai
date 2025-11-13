import torch as to

 #This method is very slow since it uses a double for, a 'tensorial' solution must be found
def cut_image(image: to.Tensor, division: int =16, flatten: bool = False)-> to.Tensor:
    """Cuts image in equal size batches, if input is [C,H,W], the output
    will have dimension [npatches,C,partion,division]

    Args:
        image (to.Tensor): Image in torch.Tensor form
        division (int): Size of each cut 

    Returns:
        to.Tensor: Fragmented image
    """
    channels, height, width = image.shape
    width_remainder = width%division
    height_remainder = height%division
    padded_image = 255*to.ones([channels,height+height_remainder,width+width_remainder])
    padded_image[:,:height,:width] = image
    nwidth = (width+width_remainder)//division
    nheight = (height+height_remainder)//division
    npatches = nwidth*nheight
    nimage = to.zeros([npatches,channels,division,division])
    for i in range(nwidth):
        for j in range(nheight):
            nimage[i+nwidth*j] = padded_image[:,j*division:(j+1)*division,i*division:(i+1)*division]
    if flatten:
        nimage = nimage.reshape(npatches,int(channels*division**2))
    return nimage 

def pos_encode(partitions:int ,hidden:int):
    """ Creates the positional encoding required by the transformer

    Args:
        length (int): lenght of the input sequence
        hidden (int): model hidden dimension

    Returns:
        to.Tensor: Positional embedding
    """
    position = to.arange(1,partitions+1,1)
    positionalEnbedding= to.stack([to.sin(position/(1e4**(i/hidden)))if i%2 == 0
                                   else to.cos(position/(1e4**((i-1)/hidden)))
                                   for i in range(hidden)]).transpose(0,1)
    return positionalEnbedding

def update_scores(bloss: to.Tensor, loss: to.Tensor,
                pred: to.Tensor, target: to.Tensor,
                acc: to.Tensor, rec: to.Tensor,
                fs: to.Tensor, pres: to.Tensor,
                nbatch: int, nclasses: int,
                accum: bool =True,):
    """_summary_

    Args:
        bloss (to.Tensor): _description_
        loss (to.Tensor): _description_
        pred (to.Tensor): _description_
        target (to.Tensor): _description_
        acc (to.Tensor): _description_
        rec (to.Tensor): _description_
        fs (to.Tensor): _description_
        pres (to.Tensor): _description_
        nbatch (int): _description_
        nclasses (int): _description_
        accum (bool, optional): _description_. Defaults to True.
    """
    if accum:
        loss[0] += bloss/nbatch
        loss[1] += bloss**2/nbatch
        for i in range(nclasses+1):
            npred = len(pred)
            if i==nclasses:
                acc[i,0] += (sum(pred==target)/npred)/nbatch
                acc[i,1] += (sum(pred==target)/npred)**2/nbatch
            else:
                vpi = sum([1 if pred[j] == i and target[j] == i else 0 for j in range(npred)])
                fpi = sum([1 if pred[j] == i and target[j] != i else 0 for j in range(npred)])
                vni = sum([1 if pred[j] != i and target[j] != i else 0 for j in range(npred)])
                fni = sum([1 if pred[j] != i and target[j] == i else 0 for j in range(npred)])
                acc[i,0] +=  ((vpi+vni)/(vpi+fpi+vni+fni))/nbatch
                acc[i,1] += ((vpi+vni)/(vpi+fpi+vni+fni))**2/nbatch
                rec[i,0] += (vpi/(vpi+fpi))/nbatch
                rec[i,1] += (vpi/(vpi+fpi))**2/nbatch
                pres[i,0] += (vpi/(vpi+fni))/nbatch
                pres[i,1] += (vpi/(vpi+fni))**2/nbatch
                fs[i,0] += (2*pres[i,0]*rec[i,0]*nbatch/(pres[i,0]+rec[i,0]))/nbatch
                fs[i,1] += (2*pres[i,0]*rec[i,0]*nbatch/(pres[i,0]+rec[i,0]))**2/nbatch
    else:
        update_scores(bloss,loss,pred,target,acc,rec,fs,pres,nbatch,nclasses,True)
        for i in range(nclasses+1):
            acc[i,1] = acc[i,1]-acc[i,0]**2
            rec[i,1] = rec[i,1]-rec[i,0]**2
            pres[i,1] = pres[i,1]-pres[i,0]**2
            fs[i,1] = fs[i,1]- fs[i,0]**2
    