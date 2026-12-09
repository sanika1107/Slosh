#!/usr/bin/env bash
# Download the AG News CSV files and a public bursty arrival trace into data/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/ag_news"
BASE=https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv
for f in train test; do
  if [ ! -s "$ROOT/data/ag_news/$f.csv" ]; then
    echo "downloading AG News $f.csv"
    curl -fL "$BASE/$f.csv" -o "$ROOT/data/ag_news/$f.csv"
  fi
done
if [ ! -s "$ROOT/data/AzureLLMInferenceTrace_conv.csv" ]; then
  echo "downloading the Azure LLM inference arrival trace (for workload.kind=trace)"
  curl -fL https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv \
    -o "$ROOT/data/AzureLLMInferenceTrace_conv.csv"
fi
wc -l "$ROOT"/data/ag_news/*.csv
