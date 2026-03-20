# Current performance (2026/20/03)

<center>

| **Metric** | **VAE** | **CNN**| **CNN (decoder)**|
|:-----------------------|:--|:--| :--|
|Mean SSIM in training   | 0.9734| 0.9932| 0.9822|
|Mean SSIM in Validation | 0.9796| 0.9940| 0.9822|
|Mean SSIM in tests      | 0.9362| 0.9937| 0.9822|
|Compression percentage  | 96.87%| 75.00%| 75.00%|



|| ![firefox](figures/firefox_logo.png) |![chrome](figures/chrome_logo.png)|![edge](figures/edge_logo.png)|![opera](figures/opera_logo.png)| ![brave](figures/brave_logo.png)|
|:-|:-|:-|:-|:-|:-|
|VAE Mean time encoding |20 ms| 40 ms | 40 ms | 40 ms  |  40 ms |  
|CNN Mean time encoding |5 ms | 4 ms  | 3 ms  | 3 ms   |  3 ms |  
|CNN Decoder Mean time encoding |2 ms | 2 ms  | 2 ms  | 2 ms   |  2 ms |  
|VAE Mean time decoding |28 ms| 56 ms| 56 ms| 56 ms | 56 ms  |
|CNN Mean time decoding |22 ms| 21 ms | 21 ms |  21 ms  | 21 ms  |
 |CNN Decoder Mean time decoding |7 ms| 9 ms | 10 ms |  10 ms  | 10 ms  |

  **VAE sample reconstruction** 

 <img src="figures/ValidationResult_VAE.png" alt="drawing" width="300"/> 
 
  **CNN sample reconstruction**

<img src="figures/ValidationResult_CNN.png" alt="drawing" width="300"/>

 </center>

# Code presentation

In this repo we can find several scripts:
 - **models.py**: Pytorch modules with the encoding and decoding models to optimize bandwidth and brightness
 - **loss_functions.py**: Pytorch modules with the loss functions to be optimized when training algorithms are executed 
 - **datareader.py**: pytorch dataset management modules. They create batches to execute the gradient descent algorithms.
 - **csv_creation.py**: Here the csv's required by datareaders.py are generated. They use the [VGGFace2 Dataset](https://paperswithcode.com/dataset/vggface2-1)
 - **constants.py**: Constants to be used for all the framework, such as target brightness or location of the VGGFace2 dataset
 - **trainer.py**: Contains functions with the optimization adn testing routines
 - **utils.py**: Miscelanious functions to help other modules
 - **main_train.py**: A CLI to train the autoencoders 
 - **convert_to_onnx.py**: A script to convert the pt models into onnx models to be used on browsers

# Dataset

The used dataset to train these models is the [VGGFace2 dataset](https://www.kaggle.com/datasets/hearfool/vggface2). VGGFace2 is a large-scale face recognition dataset. Images are downloaded from Google Image Search and have large variations in pose, age, illumination, ethnicity and profession. VGGFace2 contains images from identities spanning a wide range of different ethnicities, accents, professions and ages. All face images are captured "in the wild", with pose and emotion variations and different lighting and occlusion conditions. Face distribution for different identities is varied, from 87 to 843, with an average of 362 images for each subject. It is 2.32GB of data containing 198k images. 

# Model

Three models are shown in this repo, one simply called "VAE" that refers to a state of the art technique, other called "CNN" that represents an ad hoc solution for the environment where the model is going to be used and "CNN(decoder)" where the encoder part has been removed to accelerate the speed of the model. As seen in the results provided at the start of this repo, the VAE can achieve higher compression rates, but the inference times can be prohibitive for the application on browsers and devices without gpus. On the other hand, even though the CNN models are simpler, their inference time is lower which enables them to be used for real time videocalls. 

## VAE
The model consists of three modules that can de decoupled depending on the needs of the user. This model is inspired in this [paper](https://arxiv.org/pdf/2407.03990v1) where variational autoencoders are used to encode and decoded faces. Nonetheless, we add an additional layer to infer the best gamma correction factor. Our proposed network can be summarized with the following picture:

![full_network](figures/my_network.png)

### Encoder 

The encoder consists of four convolutional layers, with kernel size three and padding one (to mantain dimensions), each of them, followed by a downsampling operator with scale factor two and a leakyReLU activation function. Later, two independent single layer convolutional neural networks are used to predict the means and variances used to sample a latent space. 

### Decoder  

This network uses the output from the Encoder layer. The decoder consists of four convolutional layers, with kernel size three and padding one (to mantain dimensions), each of them, followed by a upsampling operator with scale factor two and a leakyReLU activation function. The output from this network should be a reconstruction of the input image

### Gamma decoder

Uses the encoded image to infer the best gamma correction factor to improve the image quality. First, it resizes the encoded image to a figure of shape (16,32,32). Then, it applies two convolutional neworks, with kernel size of 3 and padding 1 (to mantain dimensions),with downsampling and leakyReLU activations functions. Later, the tensors are flattened to apply two fully connected linear regressions with leakyReLU activation functions.

The output of this network is a tensor of size (B,1), which is used as the gamma correction factor for the [gamma correction algorithm](https://en.wikipedia.org/wiki/Gamma_correction).

## CNN

This model focuses on adding workload to the "decoder" and reduce the computational times. In this model the "encoder" reduces the image to a desired scale like 1:2 using [bilinear interpolation](https://pytorch.org/vision/main/generated/torchvision.transforms.Resize.html), and then the "decoder" resizes and predicts the missing details of the image. For the reconstruction a simple decoder with two layers is used to prevent high computational times. For this case the proposed network can be visualized with the following picture:

![full_network](figures/cnn.jpg)

## CNN(Decoder)

This model focuses on adding workload to the "decoder" and reduce the computational times. In comaprison to the previous CNN model, not only the "encoder" reduces the image to a desired scale like 1:2 using [bilinear interpolation](https://pytorch.org/vision/main/generated/torchvision.transforms.Resize.html) but the "decoder" also resizes and predicts the missing details of the image using the same resizer. Nonetheless, the gamma decoder is used to correct lightning in the video. For this case the proposed network can be visualized with the following picture where the encoder/decoder from the production enviroment is also considered:

![full_network](figures/cnngamma.png)

Clearly, since here the training is regarding the gamma decoder, the SSIM only affects the resizing part of the model. Since there are no tunable parameters for this part, the SSIM is the same for training, validation and testing. 

# Optimization routine 

For both the CNN and the VAE models, the [ADAM](https://arxiv.org/pdf/1412.6980) gradient descent routine is used to perform the optimizations. After several training loops, the learning rate of 1e-3 was found to be the most suitable for the current problem

# Loss function

In the case of the VAE and the CNN models, the loss function is the mean [Structural similarity index measure (SSIM)](https://en.wikipedia.org/wiki/Structural_similarity_index_measure). A SSIM value of 1, implies that predicted and ground truth images are equal, whereas a value of 0 says that both images are nothing alike. But, since the gradient descent looks to minimize the loss function, the loss is written as:

Loss(x,y) = |(1-SSIM(x,y))|

On the other hand, for the gamma correction  network, the mean square error (MSE) loss of the gamma factors was used, more specifically, if x is the ground truth image, gamma_x is its correction factor, y the predicted image and gamma_y, the predicted correction factor, the loss function is: 

Loss(gamma_x,gamma_y) = MSE(gamma_x,gamma_y)

# CSV generator CLI

The CLI (command line interface) found at csv_creation.py can be invoked as:


    $(src) python csv_creation.py --help

    Usage: csv_creation.py [OPTIONS]

    Options:
    --m [train|test|full]  Mode of operation
    --l INTEGER            Bright level to deduce gammas
    --s INTEGER            Size of the images for training
    --b INTEGER            Batch size for training
    --lr FLOAT             Learning rate
    --e INTEGER            Number of epochs for training
    --r FLOAT              Error stoping criterion
    --help                 Show this message and exit.

The argument --m is necessary to execute the program, and it can take three possible values: train, test or full. In case of typing *train*, the CLI only generates the csvs used for training, if *test*, the testing csvs are generated. If *full*, training and testing datasets are generated. The remaining ones are optional and their default values are:

- --l: 90
- --s: 64 
- --b: 500
- --lr: 1e-1 
- --e: 1000
- --r: 1e-7

These CSVs are required by the dataloaders. These have 2 columns, the path of the image and the gamma factor for the desired gamma correction. These vales are computed for a desired brightness level. Brightness is a number between 0 and 255, where 0 indicates full darkness and 255 full brightness, there are different ways to compute the brightness of an image. Nonetheless, here we use the following formula:

Brightness = 0.2126R+0.7152G+0.0722B 

The objective brightness is set to 90 and an optimization routine is performed by batches to compute the gamma factor for each image of the dataset. Then the training dataset is divided into two parts, where 80% of the images are used for actual training and 20% of them are used for validation.

**REMARK**: Inside of src/constants.py, the next constant must be modified:

    VGGFACE2_PATH = "/YOUR/PATH/TO/THE/DATASET/VGGFace2/"

# Trainer CLI

The CLI (command line interface) found at main_train.py can be invoked as:


    $(src) python main_train.py --help

The output should be the following: 
    
    Usage: main_train.py [OPTIONS]

    CLI interface for training AutoGamma models

    Options:
    --t TEXT                Path to your csv for training
    --v TEXT                Path to your csv for validation
    --z TEXT                Path to your csv for testing
    --s INTEGER             Size of the images for training
    --b INTEGER             Batch size for training
    --lr FLOAT              Learning rate
    --e INTEGER             Number of epochs for training
    --n TEXT                Model pt file name
    --r FLOAT               Error stoping criterion
    --c TEXT                Path to a checkpoint pt file
    --x BOOLEAN             Does only testing, --c should be required
    --mode [cnn|vae|gamma]  model to train
    --help                  Show this message and exit.


The arguments --t , --v and --z are necessary to execute the program, the remaining ones are optional and their default values are:

- --s: 128 
- --b: 200
- --lr: 1e-3
- --e: 200
- --n: "my model"
- --r: 1e-4
- --c: ""

The trainer uses your GPU if possible, so be aware of it. The batch size and training figure size should be modified depending on your GPU capabilities. The default batch size was chosen using a NVIDIA GTX 1050 ti (4GB). As the trainer uses tqdm and  tensorboard loggers, you will see two new folders /runs and /pt_models, in the first one, all the training and validation scores are saved. In the second one, the best models during the validation phase are recorded. Examples to use the CLI:

Example 1:
    $ python main_train.py --t csvs/train.csv --v csvs/validation.csv --z csvs/test.csv

Example 2:
    $ python main_train.py --t csvs/train.csv --v csvs/validation.csv --z csvs/test.csv --b 50 --lr 1e-4 --n fist_model --r 1e-3 --e 10 --s 256

After these commands are executed you will see outputs like this one:

    100%|███████████████████████████████████████████| 25/25 [00:29<00:00,  1.19s/it]
    100%|███████████████████████████████████████████| 10/10 [00:09<00:00,  1.04it/s]
    Epoch: 0, training_loss: 0.795291,  validation_loss: 0.665035
    100%|███████████████████████████████████████████| 25/25 [00:28<00:00,  1.14s/it]
    100%|███████████████████████████████████████████| 10/10 [00:08<00:00,  1.11it/s]
    Epoch: 1, training_loss: 0.620859,  validation_loss: 0.581109
    100%|███████████████████████████████████████████| 25/25 [00:28<00:00,  1.14s/it]
    100%|███████████████████████████████████████████| 10/10 [00:07<00:00,  1.28it/s]
    Epoch: 2, training_loss: 0.472419,  validation_loss: 0.372971


If you have docker installed on your computer, you can check the evolution of the training process deploying a tensorboard container with the following command:

    $ docker run -p 8888:8888 -p 6006:6006 --rm -v your/path/to/your/runs:/logdir tensorflow/tensorflow tensorboard --logdir /logdir --bind_all 

The tensorboard can be observed at http://localhost:6006
