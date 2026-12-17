# Detección temprana de deserción universitaria con redes neuronales feedforward

**Universidad del Sur — Doctorado en Sistemas Computacionales**  
**Seminario de Redes Neuronales (DSC409)**  
**Línea institucional:** Sistemas inteligentes para crear organizaciones inteligentes  
**Equipo:** VII  
**Docente:** Dr. José Alejandro Concha Uicab  
**Versión:** 3.0 (Artefacto reproducible final y defensa científica — P3)

---

## Autores y Roles Rotativos
| Integrante | ORCID | P1 (Protocolo) | P2 (Laboratorio) | P3 (Validación y Defensa) |
| :--- | :--- | :--- | :--- | :--- |
| **José Antonio Contreras Flores** | [0009-0004-6091-1268](https://orcid.org/0009-0004-6091-1268) | Ingeniería y Validación | Investigación y Validación | Validación e Investigación |
| **Karla Georgina Olivo Bernal** | [0000-0003-4673-300X](https://orcid.org/0000-0003-4673-300X) | Investigación | Ingeniería | Ingeniería |

---

## Descripción del Proyecto
Este repositorio aloja el **artefacto científico reproducible v3.0** del *Neural Research Challenge* del Seminario de Redes Neuronales (DSC409). La investigación evalúa si un perceptrón multicapa (MLP) iguala, supera o resulta inferior a un modelo de árboles potenciados por gradiente (`HistGradientBoosting`, GBDT) en la alerta temprana de deserción universitaria utilizando únicamente registros disponibles al cierre del primer semestre.

* **Pregunta de investigación:** Con la información disponible al cierre del primer semestre, ¿difiere el desempeño de una red neuronal *feedforward* (MLP) del de un modelo GBDT para detectar a los estudiantes que desertarán?
* **Hipótesis ($H_0$):** El puntaje $F_1$ de la clase deserción del MLP es igual al del GBDT ($\vert{}\Delta\vert{} < 0.02$ como margen de relevancia práctica).
* **Criterio de contraste:** Diferencia media $\Delta = F_1(\text{MLP}) - F_1(\text{GBDT})$ sobre 5 semillas (`0–4`), umbral fijo en `0.5` e intervalo de confianza al 95% mediante *bootstrap* pareado por estudiante ($B = 2\,000$).
* **Veredicto final en prueba (`test.csv`):** **No se rechaza $H_0$** (`C2_MLP_Pond_Dropout` vs. GBDT: $\Delta = +0.018$, IC 95% $[-0.015, +0.051]$). No existe evidencia estadísticamente suficiente de diferencia en $F_1$, aunque la red ponderada y regularizada reduce los falsos negativos en un $36.5\%$ respecto al árbol base ($51.0 \rightarrow 32.4$).

---

## Estructura del Repositorio

```text
├── data_raw/
│   └── data.csv                          # Dataset original UCI ID 697 (CC BY 4.0, sin modificar)
├── data/
│   ├── train.csv                         # Entrenamiento (70%, N = 3,096; 994 desertores)
│   ├── val.csv                           # Validación (15%, N = 664; 213 desertores)
│   ├── test.csv                          # Prueba sellada (15%, N = 664; 214 desertores)
│   └── MANIFEST.json                     # Huellas SHA-256 de integridad y congelamiento
├── src/
│   ├── semana2.py                        # Laboratorio experimental P2 (PyTorch CPU, 4 condiciones)
│   └── semana3_evaluacion_test.py        # Evaluación única en prueba sellada y auditoría P3
├── results/
│   ├── P1_validacion.csv                 # Métricas por semilla de la línea base P1 (scikit-learn)
│   ├── P2_validacion.csv                 # Métricas por semilla de las 4 condiciones P2
│   ├── P2_contraste_bootstrap.csv        # Intervalos de confianza pareados en validación
│   └── P2_comparativa_validacion.png     # Gráfica comparativa de F1 y Recall vs. Precisión
├── results_p3/
│   └── P3_test_por_semilla.csv           # Resultados finales por semilla en test.csv
├── anexos/
│   └── matriz_bibliografica.xlsx         # Revisión sistemática de fuentes verificables
├── CHANGELOG.md                          # Registro trazable de cambios (v1.0 -> v2.0 -> v3.0)
├── requirements.txt                      # Dependencias exactas del entorno Python
├── LICENSE                               # Código bajo licencia MIT; datos bajo CC BY 4.0
└── README.md                             # Documentación general del artefacto v3.0