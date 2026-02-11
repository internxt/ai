import copy
from tqdm import tqdm
import torch as to
from torch import nn
import torch.quantization as quantization
from torch.quantization import quantize_fx
from torch.utils.data import DataLoader
from .models import spamDetectorNaiveFeatures
from .pydanticmodels import configall
from .dataset import tokenDataset
from .utils import  loadJSON


class qspamnav(nn.Module):

    def __init__(self, spamnav : spamDetectorNaiveFeatures ):
        super(qspamnav,self).__init__()
        self.base = spamnav

        self.att_quant = to.quantization.QuantStub()

        self.class_dquant = to.quantization.DeQuantStub()
        self.feat_dquant = to.quantization.DeQuantStub()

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
            qmodel = to.quantization.quantize_dynamic(model, {to.nn.Linear}, dtype=to.qint8)
        elif tt.quantize.mode == "static":
            qmodel.qconfig = quantization.get_default_qconfig('fbgemm')
            quantization.prepare(qmodel, inplace=True)
            with to.inference_mode():
                for _, data in enumerate(tqdm(calibration_dataloader)):
                    tokens, attention, label, _, _ = data
                    tokens = tokens.to(device)
                    attention = attention.to(device)
                    label = label.to(device)
                    qmodel(tokens, attention)
            quantization.convert(qmodel, inplace=True)
    elif tt.quantize.setup == "fx":
        if tt.quantize.mode == "dynamic":
            qconfig_dict = {"": to.quantization.default_dynamic_qconfig}  # An empty key denotes the default applied to all modules
            tokens, attention, label, _, _ = next(iter(calibration_dataloader))
            preqmodel= quantize_fx.prepare_fx(qmodel, qconfig_dict,(tokens,attention))
            qmodel = quantize_fx.convert_fx(preqmodel)
        elif tt.quantize.mode == "static":
            qmodel = copy.deepcopy(model)
            qmodel.eval()
            qconfig_dict = {"": to.quantization.get_default_qconfig(backend)}
            # Prepare
            tokens, attention, label, _, _ = next(iter(calibration_dataloader))
            preqmodel= quantize_fx.prepare_fx(qmodel, qconfig_dict,(tokens,attention))
            # Calibrate - Use representative (validation) data.
            with to.inference_mode():
                for _, data in enumerate(tqdm(calibration_dataloader)):
                    tokens, attention, label, _, _ = data
                    tokens = tokens.to(device)
                    attention = attention.to(device)
                    label = label.to(device)
                    preqmodel(tokens, attention)
            # quantize
            qmodel = quantize_fx.convert_fx(preqmodel)
    return qmodel
