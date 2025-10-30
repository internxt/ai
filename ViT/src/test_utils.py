import torch as to
from vit_utils import cut_image
from test_mocks import RGBA_image_generator

def test_cutimage():
    subject_image_1 = RGBA_image_generator(1,1024,2048,10,20,30)[0]
    output_image_1 = cut_image(subject_image_1,16)
    assert output_image_1.shape[0] == ((1024+1024%16)//16)*((2048+2048%16)//16) # number of patches must be width//division*height//division
    assert output_image_1.shape[2] == output_image_1.shape[3] # The final image must be a square patch
    assert sum(output_image_1[100,:,0,0] == to.Tensor([10,20,30,255])) == 4 #The image is actually cropped in patches

    subject_image_2 = RGBA_image_generator(1,765,823,20,30,50,120)[0]
    output_image_2 = cut_image(subject_image_2,11)
    assert output_image_2.shape[0] == ((765+765%11)//11)*((823+823%11)//11) # number of patches must be width//division*height//division
    assert output_image_2.shape[2] == output_image_2.shape[3] # the final image must be a square patch
    assert sum(output_image_1[100,:,0,0] == to.Tensor([20,30,50,120])) == 4 #The image is actually cropped in patches

def test_cutimage_flatten():
    subject_image_1 = RGBA_image_generator(1,1024,2048,10,20,30)[0]
    output_image_1 = cut_image(subject_image_1,16,flatten=True)
    assert output_image_1.shape[0] == ((1024+1024%16)//16)*((2048+2048%16)//16) # number of patches must be width//division*height//division
    assert output_image_1.shape[1] == 4*16**2 # The image is flattened

    subject_image_2 = RGBA_image_generator(1,765,823,20,30,50,120)[0]
    output_image_2 = cut_image(subject_image_2,11,flatten=True)
    assert output_image_2.shape[0] == ((765+765%11)//11)*((823+823%11)//11) # number of patches must be width//division*height//division
    assert output_image_2.shape[1] == 4*11**2  # the image is flattened
