# Banco de pruebas de modelos de texto ligeros y explicables

Entrena y compara modelos tipo BERT en español para detectar contenido ilícito, y genera un informe con clasificación,
eficiencia, explicabilidad, robustez, sesgo y entidades. Sirve para decidir qué modelo usar; todavía no incluye redes
bayesianas ni HMM, que se añadirán como métodos de explicación.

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

## Tests

```bash
pytest tests
```
