# SportVision AI

Plataforma open-source inicial para análise de vídeos esportivos com visão computacional. Este repositório fornece um pipeline local de detecção e tracking, projeção opcional por homografia e métricas básicas por trajetória.

> **Estado do projeto:** starter funcional para vídeos gravados. Não implementa ainda streaming ao vivo, OCR, pose estimation, identificação de equipes, eventos táticos ou dashboard. Homografia exige pontos de calibração definidos pelo usuário; não há calibração automática.

## O que está incluído

- YOLO11 para detecção de pessoas e bolas, com tracking persistente ByteTrack via Ultralytics.
- Saída por detecção em JSONL e resumo de distância/velocidade por track.
- Conversão opcional de coordenadas da imagem para metros no campo usando homografia fornecida.
- Docker com PyTorch CUDA e Docker Compose com PostgreSQL/TimescaleDB.
- Esquema inicial para sessões, detecções, telemetria de tracks e eventos.

## Estrutura

```text
.
├── configs/sports/futebol.yaml       # dimensões e classes do esporte
├── db/init/001_schema.sql            # esquema PostgreSQL + TimescaleDB
├── examples/calibration.example.json # exemplo de correspondências da homografia
├── src/pipeline/analyzer.py          # CLI e pipeline de inferência
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Execução local

Requer Python 3.11+, FFmpeg e uma instalação de PyTorch compatível com seu hardware. Para a imagem CUDA deste projeto:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m pipeline.analyzer \
  --input /caminho/partida.mp4 \
  --output-dir ./output \
  --sport-config configs/sports/futebol.yaml
```

A primeira execução pode baixar `yolo11n.pt` do servidor de modelos do Ultralytics. É possível fornecer um peso local com `--model`.

### Homografia

Crie um JSON com pelo menos quatro pontos correspondentes em `image_points` (pixels do vídeo) e `field_points_m` (coordenadas em metros). As coordenadas de campo usam o tamanho definido no YAML; escolha pontos visíveis e não colineares.

```bash
PYTHONPATH=src python -m pipeline.analyzer \
  --input /caminho/partida.mp4 \
  --output-dir ./output \
  --sport-config configs/sports/futebol.yaml \
  --calibration examples/calibration.example.json
```

O arquivo em `examples/` é apenas ilustrativo: substitua as coordenadas de imagem pelos pontos do seu vídeo antes de usá-lo. Sem calibração, as coordenadas métricas ficam nulas e distância/velocidade não são calculadas.

## Docker com GPU NVIDIA

Instale Docker Compose e NVIDIA Container Toolkit, então crie o arquivo de ambiente local:

```bash
cp .env.example .env
# Edite POSTGRES_PASSWORD antes de expor o banco a qualquer rede não confiável.
docker compose up -d db
docker compose run --rm analyzer \
  --input /data/partida.mp4 \
  --output-dir /data/output \
  --sport-config /app/configs/sports/futebol.yaml \
  --model /models/yolo11n.pt
```

Coloque o vídeo em `./data` e os pesos em `./models`. O serviço `analyzer` solicita GPU NVIDIA; para execução em CPU, rode o comando Python localmente ou remova a reserva de GPU do serviço no Compose.

## Banco de dados

O Compose inicializa o TimescaleDB e cria o esquema a partir de `db/init/001_schema.sql`. Para conectar com as variáveis do `.env`, use `localhost:5432`. Os resultados JSONL do pipeline não são gravados automaticamente no banco nesta versão; a integração de persistência é um próximo passo.

## Limitações e próximos passos

A velocidade é calculada a partir do deslocamento entre detecções consecutivas projetadas no campo, sem suavização. Oclusões, IDs fragmentados, câmera móvel e calibração imprecisa afetam as métricas. As detecções usam as classes COCO `person` e `sports ball`; papéis como goleiro/árbitro, posse de bola, xG/xT, eventos, OCR, pose e highlights ainda não estão implementados.

Contribuições são bem-vindas. Consulte as licenças dos pesos/modelos e dos vídeos usados, respeitando os direitos de imagem e as leis aplicáveis.
