import numpy as np
import torch as to
import onnxruntime as ort
from transformers import AutoModelForSequenceClassification, ElectraConfig
from src.constants import LABELS
from src.finetune import finetunedDetector, inspectedDetector, export_finetuned_onnx
from src.onnxexport import quantize_encoder_onnx, encoder_onnx_probabilities
from tests.test_evidence import HIDDEN, TEXTS, WORDS, tiny_tokenizer


def tiny_detector() -> finetunedDetector:
    to.manual_seed(0)
    config = ElectraConfig(vocab_size=len(WORDS), embedding_size=HIDDEN, hidden_size=HIDDEN, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                           num_labels=len(LABELS))
    return finetunedDetector(AutoModelForSequenceClassification.from_config(config)).eval()


def test_encoder_onnx_matches_pytorch(tmp_path):
    tokenizer, model = tiny_tokenizer(), tiny_detector()
    output_file = str(tmp_path / "encoder.onnx")
    export_finetuned_onnx(model, tokenizer, output_file, 17)
    session = ort.InferenceSession(output_file, providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["input_ids", "attention_mask"]
    assert [o.name for o in session.get_outputs()] == ["output", "embeddings", "cls_layers", "cls_attention", "head"]
    inputs = tokenizer(TEXTS, padding=True, return_tensors="pt")
    with to.no_grad():
        logits = model(inputs["input_ids"], inputs["attention_mask"])
        inspected = inspectedDetector(model)(inputs["input_ids"], inputs["attention_mask"])
    assert to.allclose(inspected[0], logits, atol=1e-6)
    feed = {name: inputs[name].numpy().astype(np.int64) for name in ("input_ids", "attention_mask")}
    for output, expected in zip(session.run(None, feed), inspected):
        assert output.shape == tuple(expected.shape)
        assert np.abs(output - expected.numpy()).max() < 1e-4
    expected = to.softmax(logits, dim=1).numpy()
    probabilities = encoder_onnx_probabilities(output_file, tokenizer, TEXTS, "", 16, batch_size=2)
    assert np.abs(probabilities - expected).max() < 1e-4
    quantized = encoder_onnx_probabilities(quantize_encoder_onnx(output_file), tokenizer, TEXTS, "", 16)
    assert quantized.shape == (len(TEXTS), len(LABELS))
    assert np.allclose(quantized.sum(axis=1), 1, atol=1e-5)
