# 🚢 Análisis Exploratorio de Datos — Titanic

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.x-purple?logo=pandas)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 📋 Descripción

Análisis Exploratorio de Datos (EDA) completo del famoso dataset del Titanic. Este proyecto identifica los factores clave que determinaron la supervivencia de los pasajeros durante el hundimiento del RMS Titanic el 15 de abril de 1912.

## 🎯 Objetivo

Descubrir patrones y relaciones entre las características de los pasajeros y su supervivencia, respondiendo preguntas como:
- ¿Qué factores influyeron más en la supervivencia?
- ¿Existió una política real de "mujeres y niños primero"?
- ¿La clase social determinó las posibilidades de sobrevivir?

## 🛠️ Tecnologías Utilizadas

| Librería | Uso |
|----------|-----|
| `pandas` | Manipulación y análisis de datos |
| `numpy` | Operaciones numéricas |
| `matplotlib` | Visualizaciones estáticas |
| `seaborn` | Visualizaciones estadísticas |
| `plotly` | Visualizaciones interactivas |
| `scipy` | Tests estadísticos |

## 📁 Estructura del Proyecto

```
eda-titanic-portfolio/
├── eda_titanic.py              # Script principal del análisis
├── dataset_titanic_limpio.csv  # Dataset procesado (generado)
├── requirements.txt            # Dependencias del proyecto
├── README.md                   # Este archivo
├── .gitignore                  # Archivos ignorados por Git
└── visualizaciones/            # Gráficos generados
    ├── 01_mapa_valores_faltantes.png
    ├── 02_distribucion_supervivencia.png
    ├── 03_distribucion_edad.png
    ├── 04_distribucion_tarifa.png
    ├── 05_supervivencia_por_sexo.png
    ├── 06_supervivencia_por_clase.png
    ├── 07_supervivencia_por_embarque.png
    ├── 08_supervivencia_clase_sexo.png
    ├── 09_mapa_correlaciones.png
    ├── 10_edad_vs_tarifa_scatter.png
    ├── 11_feature_engineering.png
    └── 12_dashboard_resumen.png
```

## 🔑 Hallazgos Principales

1. **Sexo** — El factor más determinante: las mujeres tuvieron ~74% de supervivencia vs ~19% de los hombres.
2. **Clase social** — 1ra clase: ~63% | 2da clase: ~47% | 3ra clase: ~24%.
3. **Edad** — Los niños (0-12 años) tuvieron la tasa más alta de supervivencia.
4. **Familia** — Familias de 2-4 personas tuvieron mejor supervivencia que viajeros solos.
5. **Tarifa** — Correlación positiva entre tarifa pagada y supervivencia.

## 🚀 Cómo Ejecutar

1. **Clonar el repositorio:**
```bash
git clone https://github.com/cesarvera66/eda-titanic-portfolio.git
cd eda-titanic-portfolio
```

2. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

3. **Ejecutar el análisis:**
```bash
python eda_titanic.py
```

Las visualizaciones se guardarán automáticamente en la carpeta `visualizaciones/`.

## 📊 Visualizaciones Generadas

El script genera **12 visualizaciones profesionales** que incluyen:
- Mapas de valores faltantes
- Distribuciones de edad y tarifa
- Análisis de supervivencia por sexo, clase y puerto
- Mapa de correlaciones
- Dashboard resumen completo

## 📂 Fuente de Datos

El dataset utilizado es el famoso **Titanic Dataset**, proporcionado por [Kaggle](https://www.kaggle.com/competitions/titanic) y alojado en el repositorio de [Data Science Dojo](https://github.com/datasciencedojo/datasets).

- **Enlace directo:** [titanic.csv](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
- **Registros:** 891 pasajeros
- **Variables:** 12 (nombre, edad, sexo, clase, tarifa, supervivencia, etc.)

## ⚠️ Disclaimer

> Este proyecto fue desarrollado **exclusivamente con fines educativos y de aprendizaje** como parte de un portafolio de ciencia de datos. Los datos utilizados son de dominio público y no se utilizan con fines comerciales. Los análisis y conclusiones presentados son ejercicios académicos y no representan asesoría profesional de ningún tipo.

## 👤 Autor

**Cesar Vera**
- GitHub: [@cesarvera66](https://github.com/cesarvera66)

## 📄 Licencia

Este proyecto está bajo la Licencia MIT.
