#%% Export your cnn model to onnx
import torch as to
from models import AutoEncoder_VAE, Encoder_VAE, GammaDecoder, Encoder_CNN,Decoder_CNN, AutoEncoder_CNN
import onnx

pytorch_model : AutoEncoder_CNN = AutoEncoder_CNN()
pytorch_model.load_state_dict(to.load('pt_models/CNN.pt',weights_only=True,map_location=to.device('cpu')))
encoder_model = Encoder_CNN()
decoder_model = Decoder_CNN()
encoder_model = pytorch_model.encoder
decoder_model = pytorch_model.decoder
encoder_model.eval()
decoder_model.eval()
opset_ver =20
dummy_input_encoder  = to.zeros([1,4,480,640])
dummy_input_decoder =  encoder_model(dummy_input_encoder)
to.onnx.export(encoder_model, dummy_input_encoder, 'Encoder.onnx',
                  input_names=['input'],
                    output_names= ['output'],
                    opset_version=opset_ver,
                    dynamic_axes={
                        "input": {0:"batch",2:"height",3:"width"}, 
                        "ouput":{0:"batch",2:"height",3:"width"}
                        },
                    do_constant_folding=True)

to.onnx.export(decoder_model, dummy_input_decoder, 'Decoder.onnx',
                  input_names=['input'],
                    output_names= ['output'],
                    opset_version=opset_ver,
                    dynamic_axes={
                        "input": {0:"batch",2:"height",3:"width"},
                        "ouput":{0:"batch",2:"height",3:"width"}
                        },
                        do_constant_folding=True)

onnx_model = onnx.load("Encoder.onnx") 
onnx.checker.check_model(onnx_model) 
onnx_model = onnx.load("Decoder.onnx") 
onnx.checker.check_model(onnx_model) 
#%% Export your VAE model to Onnx
import torch as to
from models import AutoEncoder_VAE, Encoder_VAE, Decoder_VAE, GammaDecoder
pytorch_model : AutoEncoder_VAE = AutoEncoder_VAE()
pytorch_gamma : GammaDecoder = GammaDecoder()
pytorch_model.load_state_dict(to.load('pt_models/VAE.pt',weights_only=True))
pytorch_gamma.load_state_dict(to.load('pt_models/Gamma.pt',weights_only=True))

encoder_model = Encoder_VAE()
decoder_model = Decoder_VAE()
encoder_model = pytorch_model.encoder
decoder_model = pytorch_model.decoder

encoder_model.eval()
decoder_model.eval()
pytorch_gamma.eval()

opset_ver = 12
dummy_input_encoder  = to.zeros([1,4,480,640])
dummy_input_decoder =  encoder_model(dummy_input_encoder)
to.onnx.export(encoder_model, dummy_input_encoder, 'Encoder.onnx',
                  input_names=['input_encoder'],
                    output_names= ["output_encoder"],
                    opset_version=opset_ver,
                    dynamic_axes={
                        "input_encoder": {0:"batch",2:"height",3:"width"}, 
                        "ouput_encoder":{0:"batch",2:"height",3:"width"}
                        },
                    do_constant_folding=True)

to.onnx.export(decoder_model, dummy_input_decoder, 'Decoder.onnx',
                  input_names=['input_decoder'],
                    output_names= ["output_decoder"],
                    opset_version=opset_ver,
                    dynamic_axes={
                        "input_decoder": {0:"batch",2:"height",3:"width"},
                        "ouput_decoder":{0:"batch",2:"height",3:"width"}
                        },
                        do_constant_folding=True)

to.onnx.export(pytorch_gamma, dummy_input_decoder, 'Gamma.onnx',
                  input_names=['input_decoder'],
                    output_names= ["output_gamma"],
                    opset_version=opset_ver,
                    dynamic_axes={
                        "input_encoder": {0:"batch",2:"height",3:"width"}, 
                        "ouput_encoder":{0:"batch",2:"height",3:"width"}
                        },
                    do_constant_folding=True)
