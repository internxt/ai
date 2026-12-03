# Banco de pruebas de modelos de texto ligeros y explicables

Entrena y compara modelos tipo BERT en español para detectar contenido ilícito, y genera un informe con clasificación,
eficiencia, explicabilidad, robustez, sesgo y entidades. Sirve para decidir qué modelo usar; todavía no incluye redes
bayesianas ni HMM, que se añadirán como métodos de explicación (ver [Añadir un método de explicación](#añadir-un-método-de-explicación)).

## Instalación

Python 3.12. Usa la GPU (CUDA o la de Apple) si la hay y, si no, la CPU.

```bash
cd text/model_bench
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datos

`configs/datasets.yaml` describe cada dataset: de dónde se descarga, su licencia y cómo se convierten sus etiquetas en
binarias (1 = lo que el sistema tiene que detectar). Los textos no se suben al repositorio.

`manueltonneau/spanish-hate-speech-superset`, `SINAI/OffendES` y `SINAI/share` piden aceptar sus condiciones en Hugging
Face con tu cuenta. Después:

```bash
hf auth login
python scripts/check_datasets.py   # comprueba acceso, columnas y etiquetas
```

Si una columna o una etiqueta no es la esperada, el error dice cuáles son las reales y se corrige en
`configs/datasets.yaml`.

## Añadir un modelo

Una entrada en `configs/models.yaml` y su alias en la lista `models` de la fase. No hay que tocar código.

## Añadir un método de explicación

Un fichero nuevo en `src/bench/explainers/`, que se carga solo:

```python
from ..words import split_words
from . import register


def fit(model, tokenizer, texts, labels, **params):
    """Opcional: se ejecuta una vez por modelo entrenado, con la partición de entrenamiento."""
    return mi_red_bayesiana


@register("red_bayesiana", fit=fit)
def explain(model, tokenizer, text, *, target=None, state=None, **params):
    # state es lo que devolvió fit; target, la clase que hay que explicar
    return [(w.text, puntuacion) for w in split_words(text)]   # una pareja (token, puntuación) por palabra
```

Y su nombre en `explain.methods` del YAML, con sus parámetros. A partir de ahí entra en todas las métricas, tablas, gráficos y
visualizaciones.

## Anotar rationales a mano

```bash
python scripts/annotate_rationales.py --config configs/fase1.yaml --annotator ana --n 150
```

Muestra mensajes positivos del test con las palabras numeradas y guarda las que justifican la etiqueta. Cada persona usa su
alias y todas ven los mismos mensajes: una palabra cuenta si la marca al menos la mitad. La siguiente ejecución de la fase los evalúa automáticamente.

## Tests

```bash
pytest tests
```
