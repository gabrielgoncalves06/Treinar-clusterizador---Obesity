# -*- coding: utf-8 -*-

#Projeto de Normalização e Clusterização - Dataset de Obesidade


import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.utils import resample
import pickle
import warnings

warnings.filterwarnings('ignore')


print("PROJETO DE CLUSTERIZAÇÃO - OBESIDADE (VERSÃO RÁPIDA)")
print("=" * 60)

# 1. Abrir o arquivo
print("\n[1] Carregando dados...")
dados = pd.read_csv('ObesityDataSet.csv', sep=',')


print(f"Dataset: {dados.shape[0]} linhas, {dados.shape[1]} colunas")

# . Tratar valores faltantes
print("\n[2] Tratando valores faltantes...")
for col in dados.columns:
    if dados[col].isna().any():
        if dados[col].dtype in ['int64', 'float64']:
            dados[col] = dados[col].fillna(dados[col].mean())
        else:
            dados[col] = dados[col].fillna(dados[col].mode()[0])

# 3. Remover target
coluna_target = 'NObeyesdad'
if coluna_target in dados.columns:
    print(f"\n[3] Removendo coluna target '{coluna_target}'")
    dados_sem_target = dados.drop(columns=[coluna_target])
else:
    dados_sem_target = dados.copy()

# 4. Codificar variáveis categóricas
print("\n[4] Codificando variáveis categóricas...")
colunas_categoricas = dados_sem_target.select_dtypes(include=['object']).columns.tolist()
print(f"  Colunas a codificar: {colunas_categoricas}")

label_encoders = {}
dados_codificado = dados_sem_target.copy()

for col in colunas_categoricas:
    le = LabelEncoder()
    dados_codificado[col] = le.fit_transform(dados_codificado[col])
    label_encoders[col] = le
    print(f"    - '{col}' OK")

# 5. Normalização
print("\n[5] Normalizando dados...")
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_codificado)

dados_normalizados = normalizador.transform(dados_codificado)

#  Método do cotovelo
print("\n[6] Método do cotovelo (otimizado)...")

max_k = min(10, dados_normalizados.shape[0])
K_range = range(1, max_k + 1)
distancias_media = []

for k in K_range:
    print(f"  Testando K={k}...", end=" ", flush=True)
    n_init_val = min(3, max(1, dados_normalizados.shape[0] // k))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=n_init_val, max_iter=100)
    kmeans.fit(dados_normalizados)


    distorcao = kmeans.inertia_ / dados_normalizados.shape[0]
    distancias_media.append(distorcao)
    print(f"OK (distorção={distorcao:.4f})")

# 7. Determinar K ótimo
print("\n[7] Determinando K ótimo...")

if len(distancias_media) > 2:
    diferencas = []
    for i in range(1, len(distancias_media)):
        diferencas.append(distancias_media[i - 1] - distancias_media[i])

    if len(diferencas) > 2:
        numero_clusters = 3  # padrão
        for i in range(1, len(diferencas)):
            if diferencas[i] < diferencas[i - 1] * 0.5:
                numero_clusters = i + 1
                break
    else:
        numero_clusters = 3
else:
    numero_clusters = 3

print(f"  K ótimo escolhido: {numero_clusters}")

# . Treinar modelo final
print(f"\n[8] Treinando modelo final com K={numero_clusters}...")
cluster_model = KMeans(n_clusters=numero_clusters, random_state=42, n_init=10, max_iter=200)
cluster_model.fit(dados_normalizados)

# 9. Salvar modelos
print("\nSalvando modelos...")
pickle.dump(normalizador, open('normalizador_Obesidade.pkl', 'wb'))
pickle.dump(cluster_model, open('cluster_Obesidade.pkl', 'wb'))
pickle.dump(label_encoders, open('label_encoders_Obesidade.pkl', 'wb'))
pickle.dump(list(dados_codificado.columns), open('colunas_entrada.pkl', 'wb'))


# resumo
print("\n" + "=" * 60)
print("PROJETO CONCLUÍDO!")
