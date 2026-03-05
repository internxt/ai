import os
import torch as to
from torch import nn
from tqdm import tqdm
import onnxruntime as ort
from torch.utils.data import DataLoader
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
    quant_pre_process
)

from .loss import CELpen
from .dataset import tokenDataset
from .pydanticmodels import configall
from .utils import loadJSON, batch_scores, report_stats

class DataReader(CalibrationDataReader):
    def __init__(self, dataloader):
        self.data = iter(dataloader)
    
    def get_next(self):
        try:
            tokens, attention, _, _, _ = next(self.data)
            return {
                "input": tokens.cpu().numpy(),
                "attention": attention.cpu().numpy()
            }
        except StopIteration:
            return None

def onnxquant(outputname, cf: configall):
    """Quantizes a onnx model in a static way

    Args:
        outputname (_type_): _description_
        cf (configall): _description_
    """
    if cf.quantize.wtype == "u4":
        wt = QuantType.QInt4
    elif cf.quantize.wtype == "8u":
        wt = QuantType.QInt8
    elif cf.quantize.wtype == "16u":
        wt = QuantType.QInt16
    else:
        wt = QuantType.QInt8

    if cf.quantize.atype == "4u":
        at = QuantType.QInt4
    elif cf.quantize.atype == "8u":
        at = QuantType.QInt8
    elif cf.quantize.atype == "16u":
        at = QuantType.QInt16
    else:
        at = QuantType.QInt8
        
    bow = loadJSON(cf.bowpath)
    with open(cf.bowrules,"r", encoding="utf-8") as f:
        rules = f.read()
        rules = rules.split("\n")[:-1]
    calibration_dataset = tokenDataset(
            cf.training.csv_val,
            bow,
            rules,
            cf.length,
            tokenized=eval(cf.training.tokenized),
            masking=True,
        )
    calibration_dataloader = DataLoader(
        calibration_dataset,
        batch_size=cf.training.batch_size ,
        shuffle=True,
        num_workers=cf.training.numworkers,
        pin_memory=True,
    )
    prepro = os.path.join(cf.exporting.ouputonnx, cf.exporting.name+"_pre.onnx")
    qua = os.path.join(cf.exporting.ouputonnx, cf.exporting.name+"_qt.onnx")
    quant_pre_process(outputname, prepro)
    quantize_static(
        model_input=prepro,
        model_output=qua,
        calibration_data_reader= DataReader(calibration_dataloader),
        quant_format=QuantFormat.QDQ,      # QDQ for most models, QOperator for older runtimes
        weight_type=wt,
        activation_type=at,
    )
    return qua


def test_onnx(onnx_str: str, cf: configall):
    device = "cpu"
    session = ort.InferenceSession(onnx_str)
    loss_fun = nn.CrossEntropyLoss()
    bow = loadJSON(cf.bowpath)
    with open(cf.bowrules,"r", encoding="utf-8") as f:
        rules = f.read()
        rules = rules.split("\n")[:-1]
    with to.no_grad():
        for dataset in cf.testing.csv_test:
            print("*"*20)
            print("Testing onnx: "+  onnx_str+", dataset: "+dataset)
            print("*"*20)
            testing_dataset = tokenDataset(
                    dataset,
                    bow,
                    rules,
                    cf.length,
                    tokenized=eval(cf.training.tokenized),
                    masking=True,
                )
            testing_dataloader = DataLoader(
                testing_dataset,
                batch_size=cf.testing.batch_size ,
                shuffle=True,
                num_workers=cf.testing.numworkers,
                pin_memory=True,
            )
            nloader = len(testing_dataloader)
            scores = to.zeros([5, 2]).to(device)
            for _, data in enumerate(tqdm(testing_dataloader)):
                tokens, attention, label, _, _ = data
                tokens = tokens.to(device)
                attention = attention.to(device)
                label = label.to(device)
                inputs = {
                    "input": tokens.numpy(),
                    "attention": attention.numpy()
                }
                outputs = session.run(None, inputs)
                pred_label = outputs[0]
                loss = loss_fun(to.Tensor(pred_label), 1 * label)
                [acc, rec, pre, fsc] = batch_scores(to.Tensor(pred_label), label)
                scores[0, 0] += loss / nloader
                scores[0, 1] += loss**2 / nloader
                scores[1, 0] += acc / nloader
                scores[1, 1] += acc**2 / nloader
                scores[2, 0] += rec / nloader
                scores[2, 1] += rec**2 / nloader
                scores[3, 0] += pre / nloader
                scores[3, 1] += pre**2 / nloader
                scores[4, 0] += fsc / nloader
                scores[4, 1] += fsc**2 / nloader
            report_stats(0, scores)
        