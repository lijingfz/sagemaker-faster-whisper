#!/bin/bash

for i in {1..100}; do
    current_time=$(date '+%Y-%m-%d %H:%M:%S')
    inference_id="test-$(date +%s)-${i}"
    
    echo "[$current_time] Starting async invocation $i/100 (ID: $inference_id)..."
    start_time=$(date +%s)
    
    aws sagemaker-runtime invoke-endpoint-async \
        --region us-west-2 \
        --endpoint-name sgfastwhispter-0101-4async \
        --content-type application/octet-stream \
        --accept application/json \
        --inference-id "$inference_id" \
        --input-location s3://plaudai/demo-call-1.mp3
    
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    
    echo "[$current_time] Async invocation $i/100 submitted (耗时: ${duration}秒)"
    echo "----------------------------------------"
    
    sleep 1
done

echo "All 100 async invocations submitted!"
