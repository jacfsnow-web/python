# Detección temprana de deserción universitaria con redes neuronales feedforward

**Universidad del Sur — Doctorado en Sistemas Computacionales**  
**Seminario de Redes Neuronales (DSC409)**  
**Línea institucional:** Sistemas inteligentes para crear organizaciones inteligentes  
**Equipo:** VII  
**Docente:** Dr. José Alejandro Concha Uicab  

## Autores y Roles Rotativos
* **José Antonio Contreras Flores** ([ORCID 0009-0004-6091-1268](https://orcid.org/0009-0004-6091-1268)) — *P1: Ingeniería y Validación | P2: Investigación y Validación*
* **Karla Georgina Olivo Bernal** ([ORCID 0000-0003-4673-300X](https://orcid.org/0000-0003-4673-300X)) — *P1: Investigación | P2: Ingeniería*

---

## Descripción del Proyecto
Este repositorio contiene el artefacto computacional reproducible del reto de investigación experimental del Seminario de Redes Neuronales (DSC409). El estudio evalúa si una red neuronal *feedforward* (Perceptrón Multicapa, MLP) iguala, supera o resulta inferior a un modelo de árboles potenciados por gradiente (GBDT) en la detección temprana de deserción estudiantil sobre datos tabulares desbalanceados, utilizando únicamente información disponible al cierre del primer semestre.

* **Pregunta de investigación:** Con la información disponible al cierre del primer semestre, ¿difiere el desempeño de una red neuronal feedforward (MLP) del de un modelo GBDT para detectar a los estudiantes que desertarán?
* **Hipótesis ($H_0$):** El puntaje $F_1$ de la clase deserción del MLP es igual al del GBDT ($\vert{}\Delta\vert{} < 0.02$).
* **Criterio de contraste:** Diferencia media $\Delta = F_1(\text{MLP}) - F_1(\text{GBDT})$ sobre 5 semillas (`0–4`), umbral fijo en `0.5`, e intervalo de confianza al 95% mediante *bootstrap* pareado por estudiante ($B = 2\,000$).

---

## Estructura del Repositorio

```text
├── data_raw/
│   └── data.csv                          # Dataset original UCI ID 697 (CC BY 4.0, sin modificar)
├── data/
│   ├── train.csv                         # Partición de entrenamiento (70%, N = 3,096)
│   ├── val.csv                           # Partición de validación (15%, N = 664)
│   ├── test.csv                          # Partición de prueba (15%, N = 664) [SELLADA HASTA P3]
│   └── MANIFEST.json                     # Huellas SHA-256 de integridad y congelamiento
├── notebooks/
│   ├── P1_linea_base_v1.0.ipynb          # Protocolo v1.0 y línea base (Scikit-Learn)
│   └── P2_laboratorio_v2.0.ipynb         # Laboratorio experimental e innovación v2.0 (PyTorch)
├── src/
│   ├── config.py                         # Hiperparámetros y semillas congeladas
│   ├── datos.py                          # Extracción de ventana temprana (30 variables)
│   └── experimento.py                    # Definición de modelos, entrenamiento y bootstrap
├── results/
│   ├── P1_validacion.csv                 # Métricas por semilla de la línea base P1
│   ├── P2_validacion.csv                 # Métricas por semilla de las 4 condiciones P2
│   ├── P2_contraste_bootstrap.csv        # Intervalos de confianza pareados (B = 2000)
│   └── P2_comparativa_validacion.png     # Gráfica comparativa de F1 y Recall vs. Precisión
├── anexos/
│   └── matriz_bibliografica.xlsx         # Revisión sistemática de fuentes verificables
├── CHANGELOG.md                          # Registro trazable de cambios (v1.0 -> v2.0)
├── requirements.txt                      # Dependencias exactas del entorno Python
├── LICENSE                               # Código bajo licencia MIT; datos bajo CC BY 4.0
└── README.md                             # Documentación general del artefacto