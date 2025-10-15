# AmazonSageMaker
Pequeno projeto de semelhança de imagens
Mative projeto sem nome oficial, assim ajuda estudar como eu fiz e pode ser utilizado de outras formas.

Utilizar o Amazon SageMaker para treinamento e o S3 para armazenamento de dados é um padrão excelente em Machine Learning na AWS.
Para criar um projeto único, exportável para o GitHub e que utiliza bibliotecas gratuitas, a melhor abordagem é um Notebook Jupyter (que pode ser executado diretamente no SageMaker Notebook Instance ou SageMaker Studio).
O treinamento de "leitura de imagem e comparação para verificar a semelhança" geralmente é feito com um modelo de busca visual ou similaridade de imagens, onde o modelo aprende a extrair características (embeddings) das imagens. A similaridade entre duas imagens é determinada pela distância entre seus vetores de características.
Vou criar um arquivo chamado sagemaker_image_similarity.ipynb (Notebook Jupyter) que você pode subir para o SageMaker e exportar para o GitHub. Este exemplo usará a biblioteca Pytorch (gratuita e popular no SageMaker) e um modelo pré-treinado (Transfer Learning) para extrair os embeddings de imagem.
Arquivo: sagemaker_image_similarity.ipynb
Este notebook demonstra como realizar um treinamento de similaridade de imagens usando o Amazon SageMaker, acessando imagens no S3 e utilizando um modelo pré-treinado do PyTorch.

1. Configuração e Importações Iniciais
# %%
# Importações necessárias
import sagemaker
from sagemaker import get_execution_role
import boto3
import os
import io
import tarfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import torch
from torchvision import models, transforms
import torch.nn as nn

2. Configuração da AWS e S3
Defina seu bucket S3 e o prefixo onde suas imagens e artefatos de modelo serão armazenados.
# %%
# Variáveis de configuração
sagemaker_session = sagemaker.Session()
role = get_execution_role()

# Substitua 'SEU_BUCKET_S3' pelo nome do seu bucket.
# O bucket deve estar na mesma região do seu SageMaker.
bucket = 'SEU_BUCKET_S3' 
prefix = 'sagemaker/image-similarity-project'

# Conectar ao S3
s3 = boto3.client('s3')

print(f"Sagemaker Role ARN: {role}")
print(f"Bucket S3: s3://{bucket}")

3. Preparação dos Dados (Simulação)
Para este projeto, é necessário que você tenha suas imagens carregadas no S3. O código abaixo simula a listagem de imagens do seu bucket S3.
Atenção: Você deve carregar suas imagens em s3://SEU_BUCKET_S3/sagemaker/image-similarity-project/dataset/ antes de executar esta seção.
# %%
# Diretório de dados de entrada no S3
s3_data_path = f's3://{bucket}/{prefix}/dataset/'
print(f"Caminho de dados esperado: {s3_data_path}")

# --- Código para listar imagens no S3 (simulação de carregamento de dados) ---
# Você usará essa lista para a próxima etapa de extração de características

try:
    s3_resource = boto3.resource('s3')
    my_bucket = s3_resource.Bucket(bucket)
    image_keys = [obj.key for obj in my_bucket.objects.filter(Prefix=f'{prefix}/dataset/') if obj.key.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_keys:
        print("\n*** AVISO: Nenhuma imagem encontrada no caminho S3 especificado. ***")
        print("Por favor, carregue suas imagens para continuar.")
    else:
        print(f"\nTotal de imagens encontradas: {len(image_keys)}")
        print(f"Primeiras 5 imagens: {image_keys[:5]}")

except Exception as e:
    print(f"Erro ao listar S3: {e}")
    image_keys = []

4. Script de Treinamento/Extração de Características (Local)
Para um projeto de similaridade de imagem, a "leitura/treinamento" muitas vezes significa extrair as características (embeddings) das imagens. Usaremos um modelo pré-treinado do PyTorch (transfer learning) para essa extração.
# %%
# Configuração de um modelo pré-treinado (por exemplo, ResNet-18) para extração de características

# 1. Pré-processamento das Imagens
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 2. Carregar o Modelo
# Usamos o ResNet-18, um modelo popular e eficiente para extração de características.
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# 3. Remover a camada final (camada de classificação) para obter o vetor de características (embedding)
# A camada 'fc' é a última camada linear de classificação.
num_ftrs = model.fc.in_features
# Substituímos por uma camada de Identidade para extrair o vetor antes da classificação.
model.fc = nn.Identity() 

# Colocar o modelo em modo de avaliação
model.eval()

print("Modelo PyTorch (ResNet-18) configurado para extração de características.")

5. Função de Extração de Embedding de Imagem
Esta função lê uma imagem do S3, a pré-processa e extrai seu vetor de características (embedding).
# %%
def get_image_embedding(bucket_name, key, model, preprocess):
    """
    Lê uma imagem do S3, a pré-processa e extrai seu embedding usando o modelo.
    """
    try:
        # Baixar o objeto S3 na memória
        obj = s3.get_object(Bucket=bucket_name, Key=key)
        image_bytes = obj['Body'].read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Pré-processar a imagem e adicionar dimensão de batch
        img_tensor = preprocess(image).unsqueeze(0)
        
        # Extrair embedding
        with torch.no_grad():
            embedding = model(img_tensor)
            
        # Converter para array numpy e retornar
        return embedding.squeeze().numpy()
        
    except Exception as e:
        print(f"Erro ao processar a imagem {key}: {e}")
        return None

# %%
# Extrair embeddings para todas as imagens
image_embeddings = {}

if image_keys:
    print("\nIniciando extração de embeddings...")
    for key in image_keys:
        embedding = get_image_embedding(bucket, key, model, preprocess)
        if embedding is not None:
            # Armazena o embedding e o nome do arquivo (sem o prefixo S3)
            image_name = key.split('/')[-1]
            image_embeddings[image_name] = embedding
    
    print(f"\nExtração concluída. Total de embeddings: {len(image_embeddings)}")
else:
    print("\nPulando a extração de embeddings, pois nenhuma imagem foi encontrada no S3.")

6. Comparação e Cálculo de Similaridade
Usaremos a Similaridade do Cosseno (cosine_similarity) para comparar os vetores de características. Um valor mais próximo de 1 indica maior similaridade.
# %%
if image_embeddings:
    # Converter o dicionário de embeddings para DataFrame para facilitar a comparação
    embeddings_df = pd.DataFrame.from_dict(image_embeddings, orient='index')
    
    # Lista de nomes das imagens para comparação
    image_names = list(image_embeddings.keys())
    
    # Armazenar os resultados da similaridade
    similarity_results = []

    print("\nIniciando comparação de similaridade (Cosine Similarity)...")
    
    # Iterar sobre todos os pares de imagens (sem repetição e sem comparar consigo mesma)
    for i in range(len(image_names)):
        for j in range(i + 1, len(image_names)):
            img_a = image_names[i]
            img_b = image_names[j]
            
            # Reorganizar os vetores para a função cosine_similarity do scikit-learn
            vec_a = embeddings_df.loc[img_a].values.reshape(1, -1)
            vec_b = embeddings_df.loc[img_b].values.reshape(1, -1)
            
            # Calcular a similaridade
            similarity = cosine_similarity(vec_a, vec_b)[0][0]
            
            similarity_results.append({
                'Imagem_A': img_a,
                'Imagem_B': img_b,
                'Similaridade_Cosseno': similarity
            })

    # Criar um DataFrame com os resultados
    results_df = pd.DataFrame(similarity_results)
    
    # Ordenar pelos mais parecidos
    results_df = results_df.sort_values(by='Similaridade_Cosseno', ascending=False)

    print("\n--- Top 10 Pares de Imagens Mais Similares ---")
    print(results_df.head(10))
    
    # Contagem de imagens consideradas "parecidas" (exemplo: similaridade > 0.8)
    threshold = 0.8
    parecidas_count = results_df[results_df['Similaridade_Cosseno'] > threshold].shape[0]
    
    print(f"\nTotal de pares com Similaridade de Cosseno > {threshold}: {parecidas_count}")
    
    # Exportar resultados para um arquivo CSV e subir para o S3
    results_file = 'image_similarity_results.csv'
    results_df.to_csv(results_file, index=False)
    
    s3_upload_path = f'{prefix}/results/{results_file}'
    sagemaker_session.upload_data(path=results_file, bucket=bucket, key_prefix=f'{prefix}/results')
    
    print(f"\nResultados exportados para S3: s3://{bucket}/{s3_upload_path}")

Instruções para Uso e Exportação:
 * Pré-requisitos: Certifique-se de ter uma conta AWS, um bucket S3 configurado e um SageMaker Notebook Instance ou SageMaker Studio rodando. O IAM Role do SageMaker deve ter permissões para S3.
 * Carregar Imagens: Crie a estrutura de pastas no seu bucket S3: s3://SEU_BUCKET_S3/sagemaker/image-similarity-project/dataset/ e carregue suas imagens lá.
 * Criar Notebook: No seu ambiente SageMaker, crie um novo Notebook Jupyter (.ipynb) e copie e cole o código acima.
 * Ajustar Variáveis: Altere a variável bucket = 'SEU_BUCKET_S3' para o nome do seu bucket.
 * Executar: Execute todas as células do notebook sequencialmente.
 * Exportar para GitHub: Depois de rodar com sucesso, você pode baixar o arquivo 
