# -*- coding: utf-8 -*-

#Inferência Simplificada - Prever cluster de uma nova pessoa

import pickle
import pandas as pd
import numpy as np

print("=" * 50)
print("PREVISÃO DE CLUSTER - OBESIDADE")
print("=" * 50)


print("\nCarregando modelos...")

try:
    cluster_model = pickle.load(open('cluster_Obesidade.pkl', 'rb'))
    normalizador = pickle.load(open('normalizador_Obesidade.pkl', 'rb'))
    label_encoders = pickle.load(open('label_encoders_Obesidade.pkl', 'rb'))
    colunas_entrada = pickle.load(open('colunas_entrada.pkl', 'rb'))
    print("Modelos carregados com sucesso!")
    print(f"Colunas esperadas: {colunas_entrada}")
except FileNotFoundError as e:
    print(f"ERRO: Arquivo não encontrado - {e}")
    print("Execute primeiro 'obesidade_normalizacao_clustering.py'")
    exit()

def prever_cluster(dados_pessoa):
    df = pd.DataFrame([dados_pessoa])

    # Codificar colunas categóricas
    for col, le in label_encoders.items():
        if col in df.columns:
            valor = df[col].iloc[0]
            if isinstance(valor, str):
                if valor not in le.classes_:
                    print(f"  Aviso: '{valor}' não reconhecido para '{col}'. Usando '{le.classes_[0]}'")
                    valor = le.classes_[0]
                df[col] = le.transform([valor])[0]
            else:
                pass


    for col in colunas_entrada:
        if col not in df.columns:
            raise ValueError(f"Coluna '{col}' não fornecida!")

    # Garantir a ordem
    df = df[colunas_entrada]

    # Converter para numérico
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')


    if df.isna().any().any():
        print("  Aviso: Valores NA detectados, preenchendo com 0")
        df = df.fillna(0)

    # Normalização
    df_norm = normalizador.transform(df)

    # aqui vai Prever
    return cluster_model.predict(df_norm)[0]


# 3. Exemplo de teste
print("\n" + "=" * 50)
print("Exemplo")
print("=" * 50)

pessoa_teste = {
    'Gender': 'Female',
    'Age': 25,
    'Height': 1.65,
    'Weight': 60,
    'family_history_with_overweight': 'no',
    'FAVC': 'no',
    'FCVC': 3,
    'NCP': 3,
    'CAEC': 'Sometimes',
    'SMOKE': 'no',
    'CH2O': 2.5,
    'SCC': 'no',
    'FAF': 2,
    'TUE': 1,
    'CALC': 'no',
    'MTRANS': 'Public_Transportation'
}

print("\nDados da pessoa:")
for k, v in pessoa_teste.items():
    print(f"  {k}: {v}")

try:
    cluster = prever_cluster(pessoa_teste)
    print(f"\nCluster previsto: {cluster}")
except Exception as e:
    print(f"\nErro: {e}")

# 4. Modo interativo
print("\n" + "=" * 50)
print("MODO INTERATIVO")
print("=" * 50)

opcao = input("\nDeseja prever seus próprios dados? (s/n): ").lower()

if opcao == 's':
    print("\n--- Preencha os dados ---\n")

    pessoa = {}

    pessoa['Gender'] = input("Gênero (Male/Female): ")
    pessoa['Age'] = float(input("Idade: "))
    pessoa['Height'] = float(input("Altura (m, ex: 1.75): "))
    pessoa['Weight'] = float(input("Peso (kg): "))
    pessoa['family_history_with_overweight'] = input("Histórico familiar obesidade (yes/no): ")
    pessoa['FAVC'] = input("Come alimentos calóricos? (yes/no): ")
    pessoa['FCVC'] = float(input("Frequência consumo vegetais (1-3): "))
    pessoa['NCP'] = float(input("Número de refeições/dia (1-4): "))

    print("\nCAEC (come entre refeições): ")
    print("  Opções: no, Sometimes, Frequently, Always")
    pessoa['CAEC'] = input("CAEC: ")

    pessoa['SMOKE'] = input("Fumante? (yes/no): ")
    pessoa['CH2O'] = float(input("Consumo de água (litros/dia): "))
    pessoa['SCC'] = input("Monitora calorias? (yes/no): ")
    pessoa['FAF'] = float(input("Atividade física (0-3): "))
    pessoa['TUE'] = float(input("Tempo em tecnologia (horas/dia): "))

    print("\nCALC (consome álcool): ")
    print("  Opções: no, Sometimes, Frequently, Always")
    pessoa['CALC'] = input("CALC: ")

    print("\nMTRANS (meio transporte): ")
    print("  Opções: Automobile, Motorbike, Bike, Public_Transportation, Walking")
    pessoa['MTRANS'] = input("MTRANS: ")

    # Prever
    try:
        resultado = prever_cluster(pessoa)
        print(f"\n{'=' * 40}")
        print(f" RESULTADO: CLUSTER {resultado}")
        print(f"{'=' * 40}")
    except Exception as e:
        print(f"\nErro: {e}")
        print("Verifique se todas as informações foram preenchidas corretamente.")

print("\nFim!")