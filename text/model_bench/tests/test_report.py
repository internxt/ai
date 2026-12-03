from bench import report


class FakeResults:
    models = ["a", "b"]
    values = {"a": (0.80, 50.0), "b": (0.78, 20.0)}

    def __init__(self, limit_ms):
        self.cfg = {"selection": {"max_latency_p95_ms": limit_ms, "min_comprehensiveness": 0.1, "max_robustness_drop": 10,
                                  "max_fpr_gap": 20}}
        stage = {"metodos": {"aleatoria": {}, "shap": {"frente_a_aleatoria": {"ic95": [0.1, 0.2]}}}}
        self.raw = {m: {1: {"explicabilidad": stage, "eficiencia": {}, "robustez": {}, "hatecheck": {}}} for m in self.models}

    def first(self, alias, stage):
        return self.raw[alias][1][stage]

    def mean(self, alias, stage, path):
        f1, latency = self.values[alias]
        return {"clasificacion": f1, "eficiencia": latency, "explicabilidad": 0.3, "robustez": 5.0, "hatecheck": 10.0}[stage]


def test_selection_applies_the_restrictions_before_f1():
    assert report.select(FakeResults(100))[0]["modelo"] == "a"
    assert report.select(FakeResults(30))[0]["modelo"] == "b"
    winner, rows = report.select(FakeResults(10))
    assert winner is None and all(list(x["incumple"]) == ["Latencia p95 (ms)"] for x in rows)
