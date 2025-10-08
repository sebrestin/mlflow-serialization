#!/bin/bash

echo "╔════════════════════════════════════════════════════════════╗"
echo "║         MLflow Models from Code - Interactive Demo        ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Error: Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Error: Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "🚀 Starting MLflow tracking server..."
echo ""

# Start only the MLflow server
docker-compose up --build -d mlflow-server

echo ""
echo "⏳ Waiting for MLflow server to be healthy..."

# Wait for health check
timeout=60
counter=0
until docker inspect --format='{{.State.Health.Status}}' mlflow-server 2>/dev/null | grep -q "healthy"; do
    sleep 2
    counter=$((counter + 2))
    if [ $counter -ge $timeout ]; then
        echo "❌ Timeout waiting for MLflow server to be healthy"
        echo "   Check logs with: docker-compose logs mlflow-server"
        exit 1
    fi
    echo -n "."
done

echo ""
echo "✅ MLflow server is ready!"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 MLflow UI: http://localhost:5000"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Now running training..."
echo ""

# Run training
docker-compose run --rm trainer python train.py

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Training complete!"
echo ""
echo "📌 Next steps:"
echo "   1. View results: http://localhost:5000"
echo "   2. Run predictions: docker-compose run --rm trainer python predict.py"
echo "   3. Stop server: docker-compose down"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

