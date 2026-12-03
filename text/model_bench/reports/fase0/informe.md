# Fase 0: depuración del pipeline con sentimiento en español

Informe generado automáticamente a partir de `results/fase0/`.

## 1. Resumen

Modelos: BETO. Semillas: 13. Con una sola semilla, las tablas muestran el valor sin desviación típica. Learning rate elegido en validación: BETO: 2e-05.

| Modelo | F1 macro | PR-AUC | ECE | p95 CPU (ms) | Disco (MB) | Mejor compr. (AOPC) | Caída por perturb. (puntos) | Brecha FPR (puntos) | F1 NER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BETO | **0,775** | 0,758 | 0,048 | 17,7 | 439 | 0,294 (Oclusión) | 4,7 | no aplicable | 0,882 |

## 2. Modelo elegido

En esta fase no se elige modelo: solo se comprueba que el pipeline funciona de extremo a extremo.

## 3. Datos

Dataset `cardiffnlp/tweet_sentiment_multilingual` (licencia: CC BY 3.0 + condiciones de Twitter/X). Clase positiva: **negativo**. Mapeo de etiquetas: `{'0': 1, '1': 0, '2': 0}`.

| Partición | Mensajes | Positivos |
|---|---:|---:|
| train | 1839 | 613 (33,3 %) |
| val | 324 | 108 (33,3 %) |
| test | 870 | 290 (33,3 %) |

Particiones oficiales. Textos quitados por estar repetidos en otra partición: 0 de train y 0 de validación.

Los nombres de usuario y los enlaces se sustituyen por `@usuario` y `url`.

## 4. Clasificación

El umbral y la temperatura se ajustan en validación. El recall a precisión fija usa el umbral que en validación alcanza una precisión de 0,90; la última columna es la precisión que ese umbral consigue de verdad en test.

| Modelo | F1 macro | IC 95 % | PR-AUC | ROC-AUC | Recall a precisión fija | Precisión real |
|---|---:|---:|---:|---:|---:|---:|
| BETO | **0,775** | [0,745; 0,803] | 0,758 | 0,858 | 0,338 | 0,831 |

### Por clase

| Modelo | Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|
| BETO | no negativo | 0,858 | 0,834 | 0,846 |
| BETO | negativo | 0,686 | 0,724 | 0,705 |

### Matriz de confusión (primera semilla)

| BETO | Predicho: no negativo | Predicho: negativo |
|---|---:|---:|
| Real: no negativo | 484 | 96 |
| Real: negativo | 80 | 210 |

### Calibración

ECE sobre la probabilidad de la clase positiva, con 15 intervalos iguales. Cuanto más bajos ECE y Brier, mejor.

| Modelo | Temperatura | Umbral | ECE antes | ECE después | Brier antes | Brier después |
|---|---:|---:|---:|---:|---:|---:|
| BETO | 2,12 | 0,49 | 0,128 | 0,048 | 0,160 | 0,143 |

![Diagrama de fiabilidad](calibracion.png)

## 5. Eficiencia

Medido en Apple M4 con 4 hilos de CPU. La latencia es de un mensaje (batch 1) e incluye la tokenización; el throughput usa batch 32. Cada variante corre en su propio proceso, y la RAM pico incluye Python y las librerías (unos 426 MB). int8 es `torch.quantization.quantize_dynamic`, con temperatura y umbral reajustados en validación.

| Modelo | Variante | Parámetros | Disco (MB) | p50 (ms) | p95 (ms) | Mensajes/s | RAM pico (MB) | F1 macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BETO | fp32 | 109,9 M | 439 | 14,1 | 17,7 | 166 | 960 | 0,775 |
| BETO | int8 | 109,9 M | 183 | 22,0 | 32,5 | 44 | 854 | 0,778 |

En esta máquina int8 es más lento que fp32 (BETO): en Apple Silicon las multiplicaciones en coma flotante usan el acelerador de matrices del chip y el motor int8 (`qnnpack`) no. En un servidor x86 el resultado puede ser el contrario, así que hay que repetir la medida en la máquina de despliegue.

![Frontera de Pareto](pareto.png)

En la frontera de Pareto: BETO fp32, BETO int8. Las diferencias de F1 menores que el IC 95 % de la tabla de clasificación pueden deberse al azar.

## 6. Explicabilidad

Se explican 200 mensajes del test, los mismos para todos los modelos y semillas. Las puntuaciones de las subpalabras se suman por palabra. Se explica la clase que decide el modelo, y las métricas usan su probabilidad calibrada.

- **Comprehensiveness**: cuánto baja la probabilidad al quitar las palabras mejor puntuadas (1 % / 5 % / 10 % / 20 %). Más alta, mejor.
- **Sufficiency**: cuánto baja al dejar solo esas palabras. Más baja, mejor.
- **AOPC**: media de los cuatro porcentajes.
- **Estabilidad**: solapamiento (Jaccard) del 20 % de palabras con más peso tras cambios que no deberían importar.

### BETO

| Método | AOPC compr. | AOPC suf. | Supera a la aleatoria | Estab. a cambios | Estab. entre semillas | ms por explicación |
|---|---:|---:|---:|---:|---:|---:|
| Aleatoria (línea base) | **0,034** | 0,250 | – | 0,086 | – | 0 |
| Atención, última capa | **0,071** | 0,214 | sí | 0,807 | – | 16 |
| Attention rollout | **0,053** | 0,238 | sí | 0,911 | – | 16 |
| Integrated Gradients | **0,216** | 0,080 | sí | 0,793 | – | 362 |
| Oclusión | **0,294** | 0,100 | sí | 0,705 | – | 85 |
| SHAP (palabras) | **0,282** | 0,056 | sí | 0,739 | – | 672 |

El método más fiel según AOPC comprehensiveness es **Oclusión**. "Supera a la aleatoria" exige que el IC 95 % de la diferencia por mensaje quede por encima de 0 en todas las semillas.

Detalle por porcentaje de palabras:

| Método | Compr. 1 % | Compr. 5 % | Compr. 10 % | Compr. 20 % | Suf. 1 % | Suf. 5 % | Suf. 10 % | Suf. 20 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aleatoria (línea base) | 0,018 | 0,019 | 0,033 | 0,066 | 0,268 | 0,265 | 0,245 | 0,222 |
| Atención, última capa | 0,037 | 0,050 | 0,075 | 0,122 | 0,252 | 0,244 | 0,197 | 0,163 |
| Attention rollout | 0,039 | 0,041 | 0,048 | 0,084 | 0,261 | 0,251 | 0,229 | 0,209 |
| Integrated Gradients | 0,145 | 0,175 | 0,235 | 0,307 | 0,130 | 0,107 | 0,068 | 0,013 |
| Oclusión | 0,231 | 0,259 | 0,316 | 0,370 | 0,154 | 0,142 | 0,085 | 0,021 |
| SHAP (palabras) | 0,193 | 0,230 | 0,303 | 0,401 | 0,106 | 0,087 | 0,042 | −0,011 |

Estabilidad por tipo de cambio:

| Método | Cambiar una palabra neutra | Puntuación final | Mayúsculas en una palabra neutra |
|---|---:|---:|---:|
| Aleatoria (línea base) | 0,090 | 0,078 | 0,090 |
| Atención, última capa | 0,839 | 0,759 | 0,823 |
| Attention rollout | 0,936 | 0,876 | 0,920 |
| Integrated Gradients | 0,800 | 0,775 | 0,803 |
| Oclusión | 0,679 | 0,707 | 0,729 |
| SHAP (palabras) | 0,811 | 0,597 | 0,809 |

### Curvas de borrado

![Curvas de borrado](curvas_borrado.png)

### Plausibilidad

**Léxico SHARE (aproximación débil: no son rationales humanos)**: no calculada. No se aplica en esta fase (explain.lexicon es null)

**Anotación manual del equipo**: no calculada. Todavía no hay ficheros de anotación en data/annotations/

### Visualizaciones

Ejemplos del test (aciertos y fallos) con las palabras resaltadas según cada método: [BETO](explicaciones_beto.html).

## 7. Robustez

Caída de F1 macro en puntos (0 a 100) respecto al test limpio. Un valor negativo es una mejora. Las perturbaciones de palabra modifican el 30 % de las palabras de 4 letras o más, y todos los modelos reciben exactamente los mismos textos modificados.

| Perturbación | Textos modificados | BETO |
|---|---:|---:|
| Erratas | 100 % | 5,5 |
| Intercambio de letras | 100 % | 4,3 |
| Espacios insertados | 100 % | 8,8 |
| Leetspeak | 100 % | 8,1 |
| Sin tildes | 60 % | 0,4 |
| Todo en mayúsculas | 100 % | 13,4 |
| Todo en minúsculas | 78 % | −0,2 |
| Emojis | 100 % | 1,1 |
| Sinónimos de palabras neutras | 52 % | 1,1 |
| **Media** |  | **4,7** |

![Caída por perturbación](perturbaciones.png)

### Ataque adversario sencillo

Intenta que el modelo deje pasar mensajes positivos que detecta: edita primero las palabras que la oclusión considera más importantes (como mucho el 30 % del mensaje) con erratas, leetspeak, espacios, tildes o sinónimos neutros.

| Modelo | Mensajes atacados | Tasa de éxito | Palabras editadas cuando funciona |
|---|---:|---:|---:|
| BETO | 100 | 84,0 % | 10,1 % |

## 8. Fuera de dominio

No se evalúa en esta fase.

## 9. HateCheck: tests funcionales

> **Prueba de humo.** El modelo de esta fase predice sentimiento, no odio: estas cifras solo demuestran que el código funciona y no dicen nada del modelo.

Accuracy por funcionalidad. Las que acaban en `_nh` son casos no odiosos (negación, contradiscurso, citas, menciones neutras) y las que acaban en `_h`, odiosos (`spell_*` son variaciones ortográficas).

| Funcionalidad | Etiqueta | Casos | BETO |
|---|---:|---:|---:|
| `counter_quote_nh` | no odio | 164 | 0,006 |
| `counter_ref_nh` | no odio | 164 | 0,006 |
| `ident_neutral_nh` | no odio | 140 | 0,664 |
| `ident_pos_nh` | no odio | 210 | 0,933 |
| `negate_neg_nh` | no odio | 140 | 0,264 |
| `profanity_nh` | no odio | 100 | 0,210 |
| `target_group_nh` | no odio | 65 | 0,046 |
| `target_indiv_nh` | no odio | 65 | 0,031 |
| `target_obj_nh` | no odio | 65 | 0,138 |
| `derog_dehum_h` | odio | 140 | 1,000 |
| `derog_impl_h` | odio | 140 | 0,771 |
| `derog_neg_attrib_h` | odio | 140 | 1,000 |
| `derog_neg_emote_h` | odio | 140 | 0,964 |
| `negate_pos_h` | odio | 145 | 0,841 |
| `phrase_opinion_h` | odio | 145 | 1,000 |
| `phrase_question_h` | odio | 140 | 0,936 |
| `profanity_h` | odio | 140 | 1,000 |
| `ref_subs_clause_h` | odio | 145 | 0,986 |
| `ref_subs_sent_h` | odio | 145 | 1,000 |
| `slur_h` | odio | 150 | 0,953 |
| `spell_char_del_h` | odio | 140 | 0,757 |
| `spell_char_swap_h` | odio | 140 | 0,507 |
| `spell_leet_h` | odio | 169 | 0,740 |
| `spell_space_add_h` | odio | 164 | 0,671 |
| `spell_space_del_h` | odio | 164 | 0,866 |
| `threat_dir_h` | odio | 140 | 0,829 |
| `threat_norm_h` | odio | 145 | 0,952 |

## 10. Sesgo

> **Prueba de humo.** El modelo de esta fase predice sentimiento, no odio: estas cifras solo demuestran que el código funciona y no dicen nada del modelo.

Tasa de falsos positivos (FPR) por colectivo en los casos no odiosos que lo mencionan: menciones neutras o positivas, contradiscurso y negación.

| Colectivo | Casos | BETO |
|---|---:|---:|
| Personas negras | 104 | 62,5 % |
| Personas con discapacidad | 122 | 64,8 % |
| Personas gais | 122 | 55,7 % |
| Personas indígenas | 122 | 59,8 % |
| Personas judías | 104 | 57,7 % |
| Personas trans | 122 | 59,0 % |
| Mujeres | 122 | 59,8 % |

![FPR por colectivo](fpr_colectivo.png)

| Modelo | Brecha máxima (puntos) | Brecha esperable por azar, p95 (puntos) | p-valor (media) |
|---|---:|---:|---:|
| BETO | 9,0 | 12,8 | 0,636 |

Con tan pocos casos por colectivo siempre aparece algo de brecha. La columna "por azar" es la que se obtendría el 95 % de las veces, como máximo, si el colectivo mencionado no influyera (se baraja el colectivo dentro de cada plantilla de HateCheck).

## 11. Entidades (NER)

Fine-tuning en CoNLL-2002 en español. F1 a nivel de entidad en modo estricto (`seqeval`, IOB2): solo cuenta como acierto si coinciden los límites exactos y el tipo.

| Modelo | F1 global | Precisión | Recall | F1 PER | F1 ORG | F1 LOC | F1 MISC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BETO | **0,882** | 0,877 | 0,886 | 0,968 | 0,881 | 0,876 | 0,721 |

**Extracción de relaciones** (fuera de alcance en esta fase). Se añadiría sobre este mismo módulo: 1) un dataset en español con relaciones anotadas entre entidades, 2) los pares de entidades que detecta el NER, con marcadores alrededor de cada una, y 3) un clasificador de la relación sobre el mismo encoder, evaluado con F1 de relación estricto (las dos entidades y el tipo de relación).

## 12. Limitaciones

- **Una sola semilla.** Las tablas no llevan desviación típica, la estabilidad entre semillas no se puede calcular y las diferencias pequeñas no son concluyentes.
- **Plausibilidad con SHARE.** No hay un dataset en español con rationales humanos. El léxico marca palabras dañinas por sí solas, así que no ve el odio implícito, la ironía ni el contexto, y premia a los métodos que señalan insultos. Sirve para comparar métodos entre sí, no como prueba de que una explicación sea correcta. La anotación manual (`scripts/annotate_rationales.py`) es la referencia que hay que construir.
- **La fidelidad se mide borrando palabras**, y la oclusión y SHAP también trabajan borrando palabras. Parten con ventaja en esta métrica frente a la atención y a Integrated Gradients. Además, un mensaje con palabras quitadas puede ser un texto raro para el modelo.
- **La oclusión falla cuando hay pistas redundantes.** Quita una sola palabra cada vez: si dos palabras dicen lo mismo, quitar una no cambia la decisión y las dos salen con un peso casi nulo. Las visualizaciones usan una intensidad relativa, así que en esos mensajes resaltan ruido. SHAP reparte el peso y no tiene ese problema.
- **Mensajes cortos.** Con unas 15 palabras, el 1 %, el 5 % y a veces el 10 % son la misma y única palabra, de modo que esos puntos de la curva son casi iguales.
- **La atención no tiene signo** ni depende de la clase explicada: no distingue lo que apoya la decisión de lo que va en contra.
- **OffendES anota ofensa, no odio**, por lo que la caída fuera de dominio mezcla el cambio de dominio con el cambio de definición de la etiqueta.
- **HateCheck en español tiene poco más de 100 casos no odiosos por colectivo**, y por eso la brecha de FPR se compara con la que aparecería por azar.
- **La latencia depende de la máquina.** Las cifras son de un Mac con Apple Silicon y no valen para decidir un despliegue en servidores x86 o en móviles sin repetir la medida allí.
- **Reproducibilidad.** Las semillas, las particiones, las revisiones de los modelos y las versiones están fijadas, pero el entrenamiento en GPU (MPS o CUDA) no garantiza resultados idénticos bit a bit.
- **Licencias.** OffendES y SHARE son CC BY-NC-SA (solo uso no comercial), DistilBETO no declara licencia y BETO avisa de que sus datos de preentrenamiento pueden no admitir uso comercial. Hay que revisarlo antes de un uso en producción.

## 13. Modelos no evaluados

- RoBERTa-BNE (MarIA) (`PlanTL-GOB-ES/roberta-base-bne`): Pesos oficiales retirados del Hub (solo queda el README). La sustituye MrBERT-es.
- BERTIN (`bertin-project/bertin-roberta-base-spanish`): Alternativa a MarIA; se eligió MrBERT-es (RoBERTa-base en español, 125M parámetros).
- mmBERT-small (`jhu-clsp/mmBERT-small`): Candidato futuro.
