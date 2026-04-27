# -*- coding: utf-8 -*-
"""
Descrição simplificada dos Clusters - Dataset de Obesidade (CORRIGIDO)
"""

import pickle
import pandas as pd

print("=" * 20)
print("DESCRIÇÃO DOS CLUSTERS - OBESIDADE")
print("=" * 20)


print("\nCarregando modelos...")

cluster_model = pickle.load(open('cluster_Obesidade.pkl', 'rb'))
normalizador = pickle.load(open('normalizador_Obesidade.pkl', 'rb'))
label_encoders = pickle.load(open('label_encoders_Obesidade.pkl', 'rb'))
colunas_entrada = pickle.load(open('colunas_entrada.pkl', 'rb'))

dados = pd.read_csv('ObesityDataSet.csv', sep=',')


print("Preparando dados...")

for col in dados.columns:
    if dados[col].isna().any():
        if dados[col].dtype in ['int64', 'float64']:
            dados[col] = dados[col].fillna(dados[col].mean())
        else:
            dados[col] = dados[col].fillna(dados[col].mode()[0])

# Guardar target separado
target = dados['NObeyesdad'].copy()


dados_sem_target = dados.drop(columns=['NObeyesdad'])

    # Codificar apenas as colunas que estão no treinamento
for col, le in label_encoders.items():
    if col in dados_sem_target.columns:
        dados_sem_target[col] = le.transform(dados_sem_target[col])

 # Garantir a mesma ordem das colunas
dados_sem_target = dados_sem_target[colunas_entrada]

# Normalizar
dados_normalizados = normalizador.transform(dados_sem_target)

 # Atribuir clusters
dados['Cluster'] = cluster_model.predict(dados_normalizados)


dados['IMC'] = dados['Weight'] / (dados['Height'] ** 2)

# 3. Mostrar resultados
print("\n" + "=" * 20)
print("RESULTADOS POR CLUSTER")
print("=" * 20)

for i in range(cluster_model.n_clusters):
    cluster_data = dados[dados['Cluster'] == i]
    n = len(cluster_data)
    percentual = (n / len(dados)) * 100

    print(f"\n{'=' * 40}")
    print(f"CLUSTER {i} - {n} pessoas ({percentual:.1f}%)")
    print(f"{'=' * 40}")

    print(f"\n MÉDIAS:")
    print(f"     Idade:        {cluster_data['Age'].mean():.0f} anos")
    print(f"     Peso:         {cluster_data['Weight'].mean():.0f} kg")
    print(f"     Altura:       {cluster_data['Height'].mean():.2f} m")
    print(f"     IMC:          {cluster_data['IMC'].mean():.1f} kg/m²")
    print(f"     Água:         {cluster_data['CH2O'].mean():.1f} L/dia")
    print(f"     Atividade:    {cluster_data['FAF'].mean():.1f} (0-3)")

    # Nível de obesidade predominante
    nivel_mais_comum = cluster_data['NObeyesdad'].mode()[0]
    print(f"\n NÍVEL PREDOMINANTE: {nivel_mais_comum}")

    # Gênero predominante
    genero = cluster_data['Gender'].mode()[0]
    print(f" Gênero predominante: {genero}")

# Salvar
dados.to_csv('ObesityDataSet_com_clusters.csv', index=False)
print("\n" + "=" * 20)
print("ARQUIVO SALVO: ObesityDataSet_com_clusters.csv")
print("=" * 20)