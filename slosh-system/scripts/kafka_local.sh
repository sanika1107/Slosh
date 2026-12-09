#!/usr/bin/env bash
# Run Apache Kafka 3.9.1 without Docker (needs Java 17+). Data lives in .kafka/ inside the repo.
#   bash scripts/kafka_local.sh          download (first time), format and start the broker in the foreground
# Stop it with Ctrl+C.
set -euo pipefail

VERSION=3.9.1
SCALA=2.13
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/.kafka"
KAFKA="$DIR/kafka_${SCALA}-${VERSION}"
mkdir -p "$DIR"

if ! command -v java >/dev/null 2>&1; then
  echo "Java 17+ is required (macOS: brew install openjdk@17)." >&2
  exit 1
fi

if [ ! -d "$KAFKA" ]; then
  echo "Downloading Kafka ${VERSION} ..."
  curl -fL "https://archive.apache.org/dist/kafka/${VERSION}/kafka_${SCALA}-${VERSION}.tgz" -o "$DIR/kafka.tgz"
  tar -xzf "$DIR/kafka.tgz" -C "$DIR"
  rm "$DIR/kafka.tgz"
fi

CONF="$DIR/server.properties"
cat > "$CONF" <<EOF
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@localhost:9093
listeners=PLAINTEXT://localhost:9092,CONTROLLER://localhost:9093
advertised.listeners=PLAINTEXT://localhost:9092
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
log.dirs=$DIR/data
num.partitions=3
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
group.initial.rebalance.delay.ms=0
auto.create.topics.enable=true
EOF

if [ ! -f "$DIR/data/meta.properties" ]; then
  "$KAFKA/bin/kafka-storage.sh" format -t "$("$KAFKA/bin/kafka-storage.sh" random-uuid)" -c "$CONF"
fi

echo "Kafka ${VERSION} starting on localhost:9092 (Ctrl+C to stop)"
exec "$KAFKA/bin/kafka-server-start.sh" "$CONF"
