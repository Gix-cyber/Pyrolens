# Plano: Detecção de contaminantes em esteira de RSU com YOLO11

## Contexto

O documento "INTRODUÇÃO PROJETO" propõe usar visão computacional na esteira de recepção de uma usina, logo antes da moagem do RSU, para identificar contaminantes na fração orgânica (FORSU). O problema é de **detecção de objetos** (itens sobrepostos, ângulos aleatórios). O principal risco é o *domain gap*: datasets públicos são limpos e isolados, a esteira real é suja, molhada e bagunçada.

# Proposta Ampla Inicial

## Fase 1:

Elaborar uma pipeline que contemple o conjunto de datasets disponibilizados em um de classificações próprias, unificando elementos comuns em categorias mapeadas. Isso expande o total de dados disponíveis pra treinamento do modelo.

## Fase 2:

Posteriormente, como há ausencia de dados orgânicos, é interessante criar um dataset proprio com categorização de organicos. Atualmente dá pra encaixar em complemento (tudo fora dos conjuntos definidos acima), estimando com margem de erro admitida. Mas seria interessante levantar esse dataset, tanto para uso proprio quanto para utilidade comunitária.

## Viabilidade Fase 1

**Cabe no prazo e na GPU:**

- Fine-tuning de YOLO11n/s/m em 640 px na 3060 12 GB (batch 16 sem problemas). Treinos de 1 a 3 h cada, então dá para fazer vários experimentos.  
- 2 a 5 classes, dataset público mais um conjunto próprio pequeno.  
- Inferência em vídeo com tracking e métrica de composição.

**Fora de escopo (trabalho futuro):** atuador físico, sensor NIR, acesso a esteira industrial, muitas classes de material com alta acurácia.

## MVP fase 1

**"Detector de contaminantes em vídeo de esteira, com relatório de composição do lote."**

1. Modelo YOLO11 fine-tunado, poucas classes.  
2. Vídeo de esteira (dataset público de esteira e/ou esteira simulada por nós) com caixas e tracking.  
3. Relatório: "esse lote tem X% de contaminante visível" (por contagem de itens; por área se usarmos segmentação).  
4. Avaliação: mAP@50, precisão/recall por classe (recall do contaminante é o mais importante), FPS, erro entre % previsto e % contado à mão.  
5. Experimento central: treinar só em dado público, testar no nosso, depois fine-tunar e medir o ganho (o domain gap).

**Níveis:**

- **Mínimo:** dataset público, poucas classes, métricas e demo em vídeo.  
- **Alvo:** mais dataset próprio de esteira simulada e análise do domain gap.  
- **Extra:** segmentação (`yolo11-seg`), mais classes, demo em tempo real com webcam.

## Datasets: o que existe e o que serve

> **Confirmar licença, tamanho e formato de cada um antes de decidir** (TODO).

| Dataset | Tipo | Serve para | Limitação |
| :---- | :---- | :---- | :---- |
| **ZeroWaste** (f/v2) | Detecção e segmentação, frames de **esteira real** de usina de reciclagem de papel; classes tipo papelão, plástico mole, plástico rígido, metal | O mais próximo do cenário. Ótimo para o baseline. | Usina de papel, não de orgânico. Poucas classes. |
| **TACO** | Detecção/segmentação em COCO, lixo em ambiente real (ruas, praias), \~60 categorias | Diversidade de objetos, condições reais e sujeira | Não é esteira. Pouco balanceado (mapear para poucas classes). |
| **TrashNet** | **Só classificação**, \~2,5 mil fotos com fundo branco, 6 classes | Apenas referência, ou pré-treino de classificação | Não tem caixas. Fundo limpo, que é o pior caso de domain gap. Não usar como base de detecção. |
| **Roboflow Universe / Kaggle** | Vários datasets de detecção de lixo já em formato YOLO | Complemento rápido | Qualidade e licença variam. Conferir cada um e evitar rótulos inconsistentes. |
| **Dados próprios** | Esteira simulada com lixo real | O que decide o resultado | Custo de coleta e anotação. |

**Ponto importante que o doc não resolve:** nenhum desses datasets é de RSU/FORSU (orgânico misturado a contaminantes). Por isso, proposta de modelagem:

- **Detectar só contaminantes** (plástico, metal, vidro, papel/papelão) e tratar "orgânico" como o que sobra (fundo). Isso encaixa com ZeroWaste e TACO e evita ter que rotular orgânico sujo, que é muito ambíguo.  
- Orgânico como classe explícita só se coletarmos dado próprio suficiente.

**Estratégia recomendada:** mapear as classes dos datasets para uma taxonomia comum de 3 a 5 classes, pré-treinar/fine-tunar em ZeroWaste \+ TACO, e coletar 300 a 800 imagens próprias para fine-tuning e para teste. Separar treino e teste por cena/sessão.

## Decisões em aberto

1. **Escopo:** só visão, sem atuador. (?)  
2. **Taxonomia:** detectar só contaminantes, com quais classes? (o que a usina considera contaminante no FORSU.)  
3. **Dados próprios:** como simular a esteira (mesa/tapete/esteira improvisada, celular fixo com suporte, iluminação artificial fixa) e que lixo usar (limpo vs. sujo/molhado)?  
4. **Datasets:** aprovar ZeroWaste \+ TACO como base, depois de conferir licenças.  
5. **Segmentação ou caixas:** caixas para o MVP, segmentação como extra.  
6. **Papéis:** oq cada pessoa pode/vai fazer  
7. **Entregável:** formato exigido pela disciplina e data de apresentação.

## Posteriores e ideias interessantes:

Pesagem de mateirias é algo inexistente (pq é super complexo, tem muita variancia, mas talvez caiba pra alguns materiais com menos variancia, tipo papelão ou categorias mais granulares (latas metalicas de refrigerante por ex))

Pode ser interessante usar cores dos materiais pra identificar o que eles são. Por exemplo, subir a saturação de uma imagem. Um isopor não vai saturar como uma materia organica (provavelmente independente doq ela seja excluido casos especificos, mas ai margem de erro)

Também pode ser interessante forçar alguma propriedade do material (tipo temperatura que queima. Talvez fazer um disparo de laser e verificar o tempo que demora pra queimar, algo do genero)  
