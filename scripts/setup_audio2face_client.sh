#!/bin/bash
# Setup Audio2Face-3D Python client

echo "Setting up Audio2Face-3D client..."

# Clone the official repo
if [ ! -d "Audio2Face-3D-Samples" ]; then
    git clone https://github.com/NVIDIA/Audio2Face-3D-Samples.git
    echo "✓ Cloned Audio2Face-3D-Samples"
else
    echo "✓ Audio2Face-3D-Samples already exists"
fi

cd Audio2Face-3D-Samples/scripts/audio2face_3d_api_client

# Install the proto wheel
pip3 install ../../proto/sample_wheel/nvidia_ace-1.2.0-py3-none-any.whl

# Install dependencies
pip3 install -r requirements.txt

echo ""
echo "✓ Setup complete!"
echo ""
echo "The Audio2Face client is ready in: Audio2Face-3D-Samples/"
