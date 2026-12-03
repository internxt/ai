# Banco de pruebas de modelos de texto ligeros y explicables

Entrena y compara modelos tipo BERT en español para detectar contenido ilícito, y genera un informe con clasificación,
eficiencia, explicabilidad, robustez, sesgo y entidades. Sirve para decidir qué modelo usar; todavía no incluye redes
bayesianas ni HMM, que se añadirán como métodos de explicación (ver [Añadir un método de explicación](#añadir-un-método-de-explicación)).

## Estado

La Fase 0 está hecha y su informe es [reports/fase0/informe.md](reports/fase0/informe.md). Su enlace a las
visualizaciones HTML solo funciona después de ejecutar la fase, porque esos ficheros no se suben. La Fase 1 está
configurada y espera el acceso a los datasets.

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

## Ejecutar cada fase

```bash
python scripts/run_phase.py --config configs/fase0.yaml
python scripts/run_phase.py --config configs/fase1.yaml
```

| Fase | Qué hace | Informe |
|---|---|---|
| 0 | Depura todo el pipeline: BETO, 1 semilla, sentimiento en español (negativo / no negativo) | `reports/fase0/informe.md` |
| 1 | Tarea real: odio / no odio, todos los modelos, 5 semillas | `reports/informe.md` |

Cada etapa guarda su resultado y no se repite si la configuración no ha cambiado, así que una ejecución interrumpida se
retoma con el mismo comando. La caché no detecta cambios en el código: después de tocarlo, usa `--force`.

```bash
python scripts/run_phase.py --config configs/fase1.yaml --models beto --seeds 13   # solo una parte
python scripts/run_phase.py --config configs/fase1.yaml --stages robustez hatecheck
python scripts/run_phase.py --config configs/fase1.yaml --report-only              # solo rehace el informe
python scripts/estimate_time.py --from results/fase0 --config configs/fase1.yaml --train 21000 --test 6000
```

Sin GPU, `train.max_train_samples` en el YAML submuestrea el entrenamiento (estratificado). Lanza antes
`estimate_time.py` para saber cuánto va a tardar.

### Antes de la Fase 1

1. **Acceso a los datos.** Ver [Datos](#datos).
2. **Criterio de selección.** Los cuatro límites de `selection` en `configs/fase1.yaml` se fijaron el 2 de diciembre de 2026,
   antes de ver resultados, y no se cambian después.

MrBERT-es (BSC) ocupa el lugar de MarIA, porque los pesos oficiales de `roberta-base-bne` se retiraron del Hub.

## Estructura

```
configs/      models.yaml (modelos), datasets.yaml (datasets y mapeo de etiquetas), fase0.yaml, fase1.yaml
data/         particiones fijas (splits/) y anotaciones manuales (annotations/); no se suben al repositorio
src/bench/    código: pipeline.py ejecuta las etapas y report.py escribe el informe
  explainers/   métodos de explicación, uno por fichero
scripts/      comandos
tests/        pytest tests
results/      JSON y CSV por modelo y semilla; no se suben al repositorio
reports/      informes, gráficos y visualizaciones HTML (los HTML no se suben: contienen mensajes de los datasets)
runs/         checkpoints (no se suben)
```

En `results/<fase>/` están `resumen_por_semilla.csv` (todas las métricas, una fila por modelo, semilla y métrica) y
`resumen_modelos.csv` (media y desviación típica entre semillas).

## Protocolo

- Las particiones se crean una vez en `data/splits/<dataset>/` y todos los modelos leen los mismos ficheros. Se usan las
  oficiales si existen; si no, 70/10/20 estratificado, sin duplicados.
- Para cada modelo se prueban los mismos learning rates con una semilla y se elige por F1 macro en validación. Con ese valor se
  entrenan todas las semillas, con early stopping sobre la misma métrica.
- La temperatura, el umbral de decisión y el umbral de precisión fija se ajustan en validación. El test solo se lee para medir.
- Todos los métodos de explicación puntúan **palabras** del texto original, así que se pueden comparar entre modelos con
  tokenizadores distintos.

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
