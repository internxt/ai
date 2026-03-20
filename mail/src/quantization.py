import copy
from tqdm import tqdm
import torch as to
from torch import nn
from torch.ao.quantization import QuantStub, DeQuantStub, QConfigMapping, quantize_dynamic, get_default_qconfig_mapping, default_dynamic_qconfig, convert, get_default_qconfig, prepare
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.utils.data import DataLoader
from .models import spamDetectorNaiveFeatures
from .pydanticmodels import configall
from .dataset import tokenDataset
from .utils import  loadJSON


class qspamnav(nn.Module):

    def __init__(self, spamnav : spamDetectorNaiveFeatures ):
        super(qspamnav,self).__init__()
        self.base = spamnav

        self.att_quant = QuantStub()

        self.class_dquant = DeQuantStub()
        self.feat_dquant = DeQuantStub()


    def forward(self, x: to.Tensor, a: to.Tensor):
        a = self.att_quant(a)
        y, u = self.base(x, a)
        u = self.feat_dquant(u)
        y = self.class_dquant(y)
        return y, u


def quantize_spamnav(model : spamDetectorNaiveFeatures, tt : configall):
    """Generate a static quantized model of spamnav

    Args:
        model (spamDetectorNaive): Model to be quantizied
        tt (configall): configfile

    Returns:
        nn.Module: A quantizied version of the input model
    """
    device = "cpu"
    bow = loadJSON(tt.bowpath)
    with open(tt.bowrules,"r") as f:
        rules = f.read()
        rules = rules.split("\n")[:-1]
    backend = 'fbgemm'
    to.backends.quantized.engine=backend
    model.to(device)
    calibration_dataset = tokenDataset(
            tt.training.csv_val,
            bow,
            rules,
            tt.length,
            tokenized = eval(tt.training.tokenized),
            masking=True,
        )
    calibration_dataloader = DataLoader(
        calibration_dataset,
        batch_size=tt.training.batch_size,
        shuffle=True,
        num_workers=tt.training.numworkers,
        pin_memory=True,
    )

    if tt.quantize.setup == "eager":
        qmodel = qspamnav(model)
        qmodel.to(device)
        qmodel.eval()
        if tt.quantize.mode == "dynamic":
            qmodel = quantize_dynamic(model, {to.nn.Linear}, dtype=to.qint8)
        elif tt.quantize.mode == "static":
            qmodel.qconfig = get_default_qconfig('fbgemm')
            prepare(qmodel, inplace=True)
            with to.inference_mode():
                for _, data in enumerate(tqdm(calibration_dataloader)):
                    tokens, attention, label, _, _ = data
                    tokens = tokens.to(device)
                    attention = attention.to(device)
                    label = label.to(device)
                    qmodel(tokens, attention)
            convert(qmodel, inplace=True)
    elif tt.quantize.setup == "fx":
        if tt.quantize.mode == "dynamic":
            qmodel = copy.deepcopy(model)
            qconfig_mapping = QConfigMapping().set_global(default_dynamic_qconfig) # An empty key denotes the default applied to all modules
            tokens, attention, label, _, _ = next(iter(calibration_dataloader))
            preqmodel= prepare_fx(qmodel, qconfig_mapping,(tokens,attention))
            qmodel = convert_fx(preqmodel)
        elif tt.quantize.mode == "static":
            qmodel = copy.deepcopy(model)
            qmodel.eval()
            qconfig_dict = get_default_qconfig_mapping(backend)
            tokens, attention, label, _, _ = next(iter(calibration_dataloader))
            preqmodel= prepare_fx(qmodel, qconfig_dict,(tokens,attention))
            with to.no_grad():
                for _, data in enumerate(tqdm(calibration_dataloader)):
                    tokens, attention, label, _, _ = data
                    tokens = tokens.to(device)
                    attention = attention.to(device)
                    label = label.to(device)
                    preqmodel(tokens, attention)
            qmodel = convert_fx(preqmodel)
    return qmodel
