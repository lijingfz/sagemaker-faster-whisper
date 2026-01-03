#!/bin/bash

while true; do
    timestamp=$(date +%Y%m%d_%H%M%S)
    current_time=$(date '+%Y-%m-%d %H:%M:%S')
    output_file="out${timestamp}.json"
    
    echo "[$current_time] Starting invocation..."
    start_time=$(date +%s)
    
    aws sagemaker-runtime invoke-endpoint \
        --region us-west-2 \
        --endpoint-name sgfastwhispter-0101-4 \
        --content-type application/octet-stream \
        --body fileb://demo-call.mp3 \
        "$output_file"
    
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    
    echo "[$current_time] Output saved to: $output_file (执行耗时: ${duration}秒)"
    sleep 1
done
