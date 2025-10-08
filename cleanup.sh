#!/bin/bash

echo "=================================="
echo "Cleaning up MLflow Demo"
echo "=================================="
echo ""

# Stop and remove containers
echo "Stopping Docker containers..."
docker-compose down

# Remove MLflow artifacts (optional)
read -p "Do you want to remove MLflow artifacts (mlruns/)? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Removing mlruns directory..."
    rm -rf mlruns/
    echo "✓ MLflow artifacts removed"
else
    echo "Keeping MLflow artifacts"
fi

# Remove Docker images (optional)
read -p "Do you want to remove Docker images? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Removing Docker images..."
    docker-compose down --rmi all
    echo "✓ Docker images removed"
else
    echo "Keeping Docker images"
fi

echo ""
echo "✓ Cleanup complete!"

