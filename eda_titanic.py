"""
=============================================================================
🚢 ANÁLISIS EXPLORATORIO DE DATOS (EDA) - DATASET TITANIC
=============================================================================
Autor: Cesar Vera
Fecha: 2026-02-28
Descripción: Análisis completo del dataset del Titanic para identificar
             factores que influyeron en la supervivencia de los pasajeros.
=============================================================================
"""

# ============================================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Backend no interactivo para guardar imágenes
import seaborn as sns
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo global
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 13,
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.dpi': 150
})

# Crear directorio para guardar visualizaciones
VIS_DIR = 'visualizaciones'
os.makedirs(VIS_DIR, exist_ok=True)

print("=" * 70)
print("🚢  ANÁLISIS EXPLORATORIO DE DATOS — TITANIC")
print("=" * 70)


# ============================================================================
# 2. CARGA DE DATOS
# ============================================================================

print("\n📥 Cargando dataset...")

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df_original = df.copy()  # Copia de respaldo

print(f"   ✅ Dataset cargado exitosamente: {df.shape[0]} filas × {df.shape[1]} columnas")


# ============================================================================
# 3. INSPECCIÓN GENERAL
# ============================================================================

print("\n" + "=" * 70)
print("🔍  SECCIÓN 1: INSPECCIÓN GENERAL DEL DATASET")
print("=" * 70)

# 3.1 Primeras filas
print("\n📋 Primeras 5 filas del dataset:")
print(df.head().to_string())

# 3.2 Información general
print("\n📊 Información del dataset:")
print(f"   • Dimensiones: {df.shape[0]} filas × {df.shape[1]} columnas")
print(f"   • Memoria en uso: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

# 3.3 Tipos de datos
print("\n🔢 Tipos de datos:")
for col in df.columns:
    print(f"   • {col:15s} → {str(df[col].dtype):10s} | Únicos: {df[col].nunique():4d} | Ejemplo: {df[col].iloc[0]}")

# 3.4 Estadísticas descriptivas
print("\n📈 Estadísticas descriptivas (numéricas):")
print(df.describe().round(2).to_string())

print("\n📈 Estadísticas descriptivas (categóricas):")
print(df.describe(include='object').to_string())


# ============================================================================
# 4. ANÁLISIS DE VALORES FALTANTES
# ============================================================================

print("\n" + "=" * 70)
print("🕳️  SECCIÓN 2: ANÁLISIS DE VALORES FALTANTES")
print("=" * 70)

# 4.1 Conteo de nulos
nulos = df.isnull().sum()
porcentaje_nulos = (df.isnull().sum() / len(df) * 100).round(2)
tabla_nulos = pd.DataFrame({
    'Valores Faltantes': nulos,
    'Porcentaje (%)': porcentaje_nulos
}).sort_values('Porcentaje (%)', ascending=False)
tabla_nulos = tabla_nulos[tabla_nulos['Valores Faltantes'] > 0]

print("\n❌ Variables con valores faltantes:")
if len(tabla_nulos) > 0:
    print(tabla_nulos.to_string())
else:
    print("   ¡No hay valores faltantes!")

# 4.2 Visualización: Mapa de calor de valores nulos
fig, ax = plt.subplots(figsize=(14, 6))
sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='YlOrRd',
            cbar_kws={'label': 'Datos Faltantes'}, ax=ax)
ax.set_title('🗺️ Mapa de Valores Faltantes en el Dataset', fontsize=16, fontweight='bold')
ax.set_xlabel('Variables')
plt.savefig(f'{VIS_DIR}/01_mapa_valores_faltantes.png')
plt.close()
print(f"\n   💾 Guardado: {VIS_DIR}/01_mapa_valores_faltantes.png")


# ============================================================================
# 5. LIMPIEZA DE DATOS
# ============================================================================

print("\n" + "=" * 70)
print("🧹  SECCIÓN 3: LIMPIEZA DE DATOS")
print("=" * 70)

# 5.1 Imputar 'Age' con la mediana por clase
print("\n🔧 Imputando edad (Age) con la mediana por clase de pasajero...")
df['Age'] = df.groupby('Pclass')['Age'].transform(
    lambda x: x.fillna(x.median())
)
print(f"   ✅ Edades faltantes imputadas. Nulos restantes en Age: {df['Age'].isnull().sum()}")

# 5.2 Imputar 'Embarked' con la moda
print("\n🔧 Imputando puerto de embarque (Embarked) con la moda...")
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
print(f"   ✅ Embarked imputado con '{df['Embarked'].mode()[0]}'. Nulos: {df['Embarked'].isnull().sum()}")

# 5.3 Eliminar 'Cabin' (demasiados nulos)
print(f"\n🔧 Eliminando columna 'Cabin' ({porcentaje_nulos.get('Cabin', 0):.1f}% nulos — irrecuperable)...")
df.drop(columns=['Cabin'], inplace=True)
print("   ✅ Columna 'Cabin' eliminada")

# 5.4 Eliminar columnas no útiles
print("\n🔧 Eliminando columnas no relevantes: 'PassengerId', 'Ticket'...")
df.drop(columns=['PassengerId', 'Ticket'], inplace=True)
print("   ✅ Columnas eliminadas")

# 5.5 Verificación final
print(f"\n✅ Dataset limpio: {df.shape[0]} filas × {df.shape[1]} columnas")
print(f"   Valores faltantes totales: {df.isnull().sum().sum()}")

# Crear columna de supervivencia como string para seaborn
df['Survived_str'] = df['Survived'].map({0: 'No Sobrevivió', 1: 'Sobrevivió'})


# ============================================================================
# 6. ANÁLISIS UNIVARIADO
# ============================================================================

print("\n" + "=" * 70)
print("📊  SECCIÓN 4: ANÁLISIS UNIVARIADO")
print("=" * 70)

# 6.1 Distribución de Supervivencia
print("\n👥 Distribución de Supervivencia:")
surv_counts = df['Survived'].value_counts()
print(f"   • No sobrevivieron: {surv_counts[0]} ({surv_counts[0]/len(df)*100:.1f}%)")
print(f"   • Sobrevivieron:    {surv_counts[1]} ({surv_counts[1]/len(df)*100:.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Barras
colors = ['#e74c3c', '#2ecc71']
bars = axes[0].bar(['No Sobrevivió', 'Sobrevivió'], surv_counts.values, color=colors,
                    edgecolor='white', linewidth=2)
for bar, val in zip(bars, surv_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                 f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom',
                 fontweight='bold', fontsize=13)
axes[0].set_title('Distribución de Supervivencia', fontweight='bold')
axes[0].set_ylabel('Cantidad de Pasajeros')

# Pie chart
axes[1].pie(surv_counts.values, labels=['No Sobrevivió', 'Sobrevivió'],
            colors=colors, autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 13, 'fontweight': 'bold'},
            explode=(0.05, 0.05), shadow=True)
axes[1].set_title('Proporción de Supervivencia', fontweight='bold')

plt.suptitle('🚢 ¿Quiénes Sobrevivieron al Titanic?', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/02_distribucion_supervivencia.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/02_distribucion_supervivencia.png")

# 6.2 Distribución de Edad
print("\n🎂 Distribución de Edad:")
print(f"   • Media:   {df['Age'].mean():.1f} años")
print(f"   • Mediana: {df['Age'].median():.1f} años")
print(f"   • Mín:     {df['Age'].min():.1f} años")
print(f"   • Máx:     {df['Age'].max():.1f} años")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histograma
axes[0].hist(df['Age'], bins=30, color='#3498db', edgecolor='white', alpha=0.8)
axes[0].axvline(df['Age'].mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f"Media: {df['Age'].mean():.1f}")
axes[0].axvline(df['Age'].median(), color='#f39c12', linestyle='--', linewidth=2, label=f"Mediana: {df['Age'].median():.1f}")
axes[0].set_title('Distribución de Edad', fontweight='bold')
axes[0].set_xlabel('Edad')
axes[0].set_ylabel('Frecuencia')
axes[0].legend()

# KDE
sns.kdeplot(data=df, x='Age', hue='Survived_str', fill=True, ax=axes[1],
            palette={'No Sobrevivió': '#e74c3c', 'Sobrevivió': '#2ecc71'}, alpha=0.5)
axes[1].set_title('Densidad de Edad por Supervivencia', fontweight='bold')
axes[1].set_xlabel('Edad')
axes[1].legend(['No Sobrevivió', 'Sobrevivió'])

plt.suptitle('🎂 Análisis de la Edad de los Pasajeros', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/03_distribucion_edad.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/03_distribucion_edad.png")

# 6.3 Distribución de Tarifa
print(f"\n💰 Distribución de Tarifa (Fare):")
print(f"   • Media:   ${df['Fare'].mean():.2f}")
print(f"   • Mediana: ${df['Fare'].median():.2f}")
print(f"   • Máx:     ${df['Fare'].max():.2f}")

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df, x='Pclass', y='Fare', hue='Survived_str',
            palette={'No Sobrevivió': '#e74c3c', 'Sobrevivió': '#2ecc71'}, ax=ax)
ax.set_title('💰 Distribución de Tarifa por Clase y Supervivencia', fontsize=16, fontweight='bold')
ax.set_xlabel('Clase del Pasajero')
ax.set_ylabel('Tarifa ($)')
ax.legend(title='Supervivencia', labels=['No Sobrevivió', 'Sobrevivió'])
plt.savefig(f'{VIS_DIR}/04_distribucion_tarifa.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/04_distribucion_tarifa.png")


# ============================================================================
# 7. ANÁLISIS BIVARIADO
# ============================================================================

print("\n" + "=" * 70)
print("🔗  SECCIÓN 5: ANÁLISIS BIVARIADO")
print("=" * 70)

# 7.1 Supervivencia por Sexo
print("\n👫 Supervivencia por Sexo:")
surv_sex = df.groupby('Sex')['Survived'].mean() * 100
for sex, rate in surv_sex.items():
    emoji = "👩" if sex == "female" else "👨"
    print(f"   {emoji} {sex.capitalize():8s}: {rate:.1f}% sobrevivieron")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.countplot(data=df, x='Sex', hue='Survived_str', palette={'No Sobrevivió': '#e74c3c', 'Sobrevivió': '#2ecc71'}, ax=axes[0])
axes[0].set_title('Conteo por Sexo y Supervivencia', fontweight='bold')
axes[0].set_xlabel('Sexo')
axes[0].set_ylabel('Cantidad')
axes[0].legend(title='Supervivencia', labels=['No Sobrevivió', 'Sobrevivió'])

surv_sex.plot(kind='bar', color=['#3498db', '#e91e63'], edgecolor='white', ax=axes[1])
axes[1].set_title('Tasa de Supervivencia por Sexo (%)', fontweight='bold')
axes[1].set_xlabel('Sexo')
axes[1].set_ylabel('Tasa de Supervivencia (%)')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
for i, (sex, rate) in enumerate(surv_sex.items()):
    axes[1].text(i, rate + 1, f'{rate:.1f}%', ha='center', fontweight='bold', fontsize=13)

plt.suptitle('👫 Supervivencia según el Sexo — "Mujeres y niños primero"',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/05_supervivencia_por_sexo.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/05_supervivencia_por_sexo.png")

# 7.2 Supervivencia por Clase
print("\n🎫 Supervivencia por Clase:")
surv_class = df.groupby('Pclass')['Survived'].mean() * 100
for cls, rate in surv_class.items():
    print(f"   • Clase {cls}: {rate:.1f}% sobrevivieron")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.countplot(data=df, x='Pclass', hue='Survived_str', palette={'No Sobrevivió': '#e74c3c', 'Sobrevivió': '#2ecc71'}, ax=axes[0])
axes[0].set_title('Conteo por Clase y Supervivencia', fontweight='bold')
axes[0].set_xlabel('Clase')
axes[0].set_ylabel('Cantidad')
axes[0].legend(title='Supervivencia', labels=['No Sobrevivió', 'Sobrevivió'])

surv_class.plot(kind='bar', color=['#f1c40f', '#3498db', '#e74c3c'], edgecolor='white', ax=axes[1])
axes[1].set_title('Tasa de Supervivencia por Clase (%)', fontweight='bold')
axes[1].set_xlabel('Clase')
axes[1].set_ylabel('Tasa de Supervivencia (%)')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
for i, (cls, rate) in enumerate(surv_class.items()):
    axes[1].text(i, rate + 1, f'{rate:.1f}%', ha='center', fontweight='bold', fontsize=13)

plt.suptitle('🎫 La Clase Social Determinó la Supervivencia', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/06_supervivencia_por_clase.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/06_supervivencia_por_clase.png")

# 7.3 Supervivencia por Puerto de Embarque
print("\n⚓ Supervivencia por Puerto de Embarque:")
puertos = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
surv_emb = df.groupby('Embarked')['Survived'].mean() * 100
for port, rate in surv_emb.items():
    print(f"   • {puertos[port]:15s} ({port}): {rate:.1f}%")

fig, ax = plt.subplots(figsize=(10, 6))
surv_emb_named = surv_emb.rename(index=puertos)
bars = surv_emb_named.plot(kind='bar', color=['#1abc9c', '#9b59b6', '#e67e22'], edgecolor='white', ax=ax)
ax.set_title('⚓ Tasa de Supervivencia por Puerto de Embarque', fontsize=16, fontweight='bold')
ax.set_xlabel('Puerto de Embarque')
ax.set_ylabel('Tasa de Supervivencia (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, (port, rate) in enumerate(surv_emb_named.items()):
    ax.text(i, rate + 1, f'{rate:.1f}%', ha='center', fontweight='bold', fontsize=13)
plt.savefig(f'{VIS_DIR}/07_supervivencia_por_embarque.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/07_supervivencia_por_embarque.png")


# ============================================================================
# 8. ANÁLISIS MULTIVARIADO
# ============================================================================

print("\n" + "=" * 70)
print("🎯  SECCIÓN 6: ANÁLISIS MULTIVARIADO")
print("=" * 70)

# 8.1 Supervivencia por Clase y Sexo (combinado)
print("\n📊 Supervivencia por Clase y Sexo (combinado):")
surv_cls_sex = df.groupby(['Pclass', 'Sex'])['Survived'].mean() * 100
print(surv_cls_sex.round(1).to_string())

fig, ax = plt.subplots(figsize=(12, 6))
surv_pivot = df.pivot_table(values='Survived', index='Pclass', columns='Sex', aggfunc='mean') * 100
surv_pivot.plot(kind='bar', color=['#e91e63', '#3498db'], edgecolor='white', ax=ax)
ax.set_title('🎯 Supervivencia por Clase y Sexo', fontsize=16, fontweight='bold')
ax.set_xlabel('Clase del Pasajero')
ax.set_ylabel('Tasa de Supervivencia (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title='Sexo', labels=['Mujer', 'Hombre'])
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontweight='bold')
plt.savefig(f'{VIS_DIR}/08_supervivencia_clase_sexo.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/08_supervivencia_clase_sexo.png")

# 8.2 Mapa de correlaciones
print("\n🔥 Mapa de correlaciones:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation, dtype=bool))
sns.heatmap(correlation, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=2, ax=ax,
            cbar_kws={'label': 'Coeficiente de Correlación'})
ax.set_title('🔥 Mapa de Correlaciones', fontsize=16, fontweight='bold')
plt.savefig(f'{VIS_DIR}/09_mapa_correlaciones.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/09_mapa_correlaciones.png")

# Correlaciones con Survived
print("\n📌 Correlaciones con Supervivencia:")
corr_survived = correlation['Survived'].drop('Survived').sort_values(ascending=False)
for var, corr in corr_survived.items():
    direction = "📈" if corr > 0 else "📉"
    strength = "Fuerte" if abs(corr) > 0.3 else "Moderada" if abs(corr) > 0.1 else "Débil"
    print(f"   {direction} {var:12s}: {corr:+.3f} ({strength})")

# 8.3 Edad vs Tarifa coloreado por supervivencia
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(df['Age'], df['Fare'], c=df['Survived'],
                     cmap='RdYlGn', alpha=0.6, edgecolors='white', s=50)
ax.set_title('🎯 Edad vs Tarifa — Coloreado por Supervivencia', fontsize=16, fontweight='bold')
ax.set_xlabel('Edad')
ax.set_ylabel('Tarifa ($)')
cbar = plt.colorbar(scatter)
cbar.set_label('Supervivencia (0 = No, 1 = Sí)')
plt.savefig(f'{VIS_DIR}/10_edad_vs_tarifa_scatter.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/10_edad_vs_tarifa_scatter.png")


# ============================================================================
# 9. FEATURE ENGINEERING
# ============================================================================

print("\n" + "=" * 70)
print("⚙️  SECCIÓN 7: FEATURE ENGINEERING")
print("=" * 70)

# 9.1 Extraer título del nombre
print("\n🏷️ Extrayendo títulos del nombre...")
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
print(f"   Títulos encontrados: {df['Title'].unique().tolist()}")

# Agrupar títulos raros
title_mapping = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
    'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
    'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
    'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
    'Capt': 'Rare', 'Sir': 'Rare'
}
df['Title'] = df['Title'].map(title_mapping).fillna('Rare')
print(f"   Títulos agrupados: {df['Title'].value_counts().to_dict()}")

# Supervivencia por título
surv_title = df.groupby('Title')['Survived'].mean() * 100
print("\n   Supervivencia por título:")
for title, rate in surv_title.sort_values(ascending=False).items():
    print(f"   • {title:8s}: {rate:.1f}%")

# 9.2 Crear variable de tamaño familiar
print("\n👨‍👩‍👧‍👦 Creando variable de tamaño familiar...")
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
print(f"   • Viajeros solos: {df['IsAlone'].sum()} ({df['IsAlone'].mean()*100:.1f}%)")
print(f"   • Con familia:    {(1 - df['IsAlone']).sum()} ({(1-df['IsAlone'].mean())*100:.1f}%)")

# Supervivencia solos vs con familia
surv_alone = df.groupby('IsAlone')['Survived'].mean() * 100
print(f"\n   Supervivencia:")
print(f"   • Solos:       {surv_alone[1]:.1f}%")
print(f"   • Con familia: {surv_alone[0]:.1f}%")

# 9.3 Categorizar edad
print("\n📊 Categorizando edades...")
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 50, 80],
                         labels=['Niño', 'Adolescente', 'Adulto Joven', 'Adulto', 'Mayor'])
surv_age = df.groupby('AgeGroup', observed=True)['Survived'].mean() * 100
print("   Supervivencia por grupo de edad:")
for grupo, rate in surv_age.sort_values(ascending=False).items():
    print(f"   • {grupo:16s}: {rate:.1f}%")

# Visualización de features creadas
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Título
surv_title.sort_values().plot(kind='barh', color='#3498db', edgecolor='white', ax=axes[0])
axes[0].set_title('Supervivencia por Título', fontweight='bold')
axes[0].set_xlabel('Tasa de Supervivencia (%)')
for i, (idx, val) in enumerate(surv_title.sort_values().items()):
    axes[0].text(val + 0.5, i, f'{val:.1f}%', va='center', fontweight='bold')

# Tamaño familiar
surv_fam = df.groupby('FamilySize')['Survived'].mean() * 100
surv_fam.plot(kind='bar', color='#9b59b6', edgecolor='white', ax=axes[1])
axes[1].set_title('Supervivencia por Tamaño de Familia', fontweight='bold')
axes[1].set_xlabel('Tamaño de Familia')
axes[1].set_ylabel('Tasa de Supervivencia (%)')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

# Grupo de edad
surv_age.plot(kind='bar', color='#e67e22', edgecolor='white', ax=axes[2])
axes[2].set_title('Supervivencia por Grupo de Edad', fontweight='bold')
axes[2].set_xlabel('Grupo de Edad')
axes[2].set_ylabel('Tasa de Supervivencia (%)')
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=30)

plt.suptitle('⚙️ Variables Creadas y su Relación con la Supervivencia',
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/11_feature_engineering.png')
plt.close()
print(f"\n   💾 Guardado: {VIS_DIR}/11_feature_engineering.png")


# ============================================================================
# 10. TESTS ESTADÍSTICOS
# ============================================================================

print("\n" + "=" * 70)
print("🧪  SECCIÓN 8: TESTS ESTADÍSTICOS")
print("=" * 70)

# 10.1 Chi-cuadrado: Sexo vs Supervivencia
contingencia_sex = pd.crosstab(df['Sex'], df['Survived'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingencia_sex)
print(f"\n📐 Test Chi-cuadrado: Sexo vs Supervivencia")
print(f"   • Chi² = {chi2:.2f}, p-valor = {p_value:.2e}")
print(f"   • {'✅ Relación SIGNIFICATIVA' if p_value < 0.05 else '❌ NO significativa'} (α = 0.05)")

# 10.2 Chi-cuadrado: Clase vs Supervivencia
contingencia_cls = pd.crosstab(df['Pclass'], df['Survived'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingencia_cls)
print(f"\n📐 Test Chi-cuadrado: Clase vs Supervivencia")
print(f"   • Chi² = {chi2:.2f}, p-valor = {p_value:.2e}")
print(f"   • {'✅ Relación SIGNIFICATIVA' if p_value < 0.05 else '❌ NO significativa'} (α = 0.05)")

# 10.3 T-test: Edad de sobrevivientes vs no sobrevivientes
age_survived = df[df['Survived'] == 1]['Age']
age_not_survived = df[df['Survived'] == 0]['Age']
t_stat, p_value = stats.ttest_ind(age_survived, age_not_survived)
print(f"\n📐 Test T (independiente): Edad sobrevivientes vs no sobrevivientes")
print(f"   • t = {t_stat:.2f}, p-valor = {p_value:.4f}")
print(f"   • {'✅ Diferencia SIGNIFICATIVA' if p_value < 0.05 else '❌ NO significativa'} (α = 0.05)")
print(f"   • Media sobrevivientes:    {age_survived.mean():.1f} años")
print(f"   • Media no sobrevivientes: {age_not_survived.mean():.1f} años")


# ============================================================================
# 11. VISUALIZACIÓN FINAL: RESUMEN INTERACTIVO
# ============================================================================

print("\n" + "=" * 70)
print("🎨  SECCIÓN 9: RESUMEN VISUAL FINAL")
print("=" * 70)

# Dashboard resumen
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# 1. Supervivencia general
colors = ['#e74c3c', '#2ecc71']
axes[0, 0].pie(df['Survived'].value_counts().values,
               labels=['No Sobrevivió', 'Sobrevivió'],
               colors=colors, autopct='%1.1f%%', startangle=90,
               textprops={'fontsize': 12, 'fontweight': 'bold'},
               explode=(0.03, 0.08), shadow=True)
axes[0, 0].set_title('Supervivencia General', fontweight='bold', fontsize=14)

# 2. Por sexo
surv_data = df.groupby(['Sex', 'Survived']).size().unstack(fill_value=0)
surv_data.plot(kind='bar', stacked=True, color=colors, edgecolor='white', ax=axes[0, 1])
axes[0, 1].set_title('Supervivencia por Sexo', fontweight='bold', fontsize=14)
axes[0, 1].set_xticklabels(['Mujer', 'Hombre'], rotation=0)
axes[0, 1].legend(title='', labels=['No Sobrevivió', 'Sobrevivió'])

# 3. Distribución de edad por supervivencia
sns.violinplot(data=df, x='Survived_str', y='Age', palette={'No Sobrevivió': '#e74c3c', 'Sobrevivió': '#2ecc71'},
               ax=axes[1, 0], inner='quartile', order=['No Sobrevivió', 'Sobrevivió'])
axes[1, 0].set_title('Distribución de Edad por Supervivencia', fontweight='bold', fontsize=14)
axes[1, 0].set_xticklabels(['No Sobrevivió', 'Sobrevivió'])

# 4. Supervivencia por clase y sexo
surv_heatmap = df.pivot_table(values='Survived', index='Pclass', columns='Sex',
                                aggfunc='mean') * 100
sns.heatmap(surv_heatmap, annot=True, fmt='.1f', cmap='RdYlGn',
            linewidths=2, ax=axes[1, 1], cbar_kws={'label': '%'},
            annot_kws={'fontsize': 16, 'fontweight': 'bold'})
axes[1, 1].set_title('% Supervivencia: Clase × Sexo', fontweight='bold', fontsize=14)
axes[1, 1].set_yticklabels(['1ra Clase', '2da Clase', '3ra Clase'], rotation=0)
axes[1, 1].set_xticklabels(['Mujer', 'Hombre'])

plt.suptitle('🚢 DASHBOARD RESUMEN — ANÁLISIS DEL TITANIC',
             fontsize=20, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{VIS_DIR}/12_dashboard_resumen.png')
plt.close()
print(f"   💾 Guardado: {VIS_DIR}/12_dashboard_resumen.png")


# ============================================================================
# 12. CONCLUSIONES
# ============================================================================

print("\n" + "=" * 70)
print("📝  CONCLUSIONES DEL ANÁLISIS")
print("=" * 70)

print("""
🔑 HALLAZGOS PRINCIPALES:

1. 👫 SEXO — El factor más determinante:
   • Las mujeres tuvieron ~74% de supervivencia vs ~19% de los hombres.
   • Confirma la política "mujeres y niños primero".

2. 🎫 CLASE SOCIAL — Fuerte influencia:
   • 1ra clase: ~63% | 2da clase: ~47% | 3ra clase: ~24%
   • Los pasajeros de 1ra clase tuvieron acceso prioritario a botes.

3. 🎂 EDAD — Los niños tuvieron prioridad:
   • Los niños (0-12 años) tuvieron la tasa más alta de supervivencia.
   • Los adultos mayores tuvieron la tasa más baja.

4. 👨‍👩‍👧‍👦 FAMILIA — Viajar acompañado ayudó:
   • Familias de 2-4 personas tuvieron mejor supervivencia.
   • Viajar solo o en grupos muy grandes redujo las chances.

5. 💰 TARIFA — Correlación con supervivencia:
   • Mayores tarifas se asocian con mayor supervivencia.
   • Refleja la relación entre clase social y acceso a botes.

6. ⚓ PUERTO — Cherbourg tuvo más sobrevivientes:
   • Probablemente por mayor proporción de pasajeros de 1ra clase.

🎯 CONCLUSIÓN GENERAL:
   La supervivencia en el Titanic estuvo determinada principalmente
   por el sexo, la clase social y la edad del pasajero, reflejando
   las normas sociales y las prioridades de evacuación de la época.
""")

# Guardar el dataset limpio
df.to_csv('dataset_titanic_limpio.csv', index=False)
print(f"💾 Dataset limpio guardado como: dataset_titanic_limpio.csv")

print("\n" + "=" * 70)
print("✅ ¡ANÁLISIS COMPLETADO EXITOSAMENTE!")
print(f"📂 Todas las visualizaciones están en: ./{VIS_DIR}/")
print("=" * 70)
