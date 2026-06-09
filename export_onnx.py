from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

model_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
save_directory = "./onnx_cross_encoder"

print(f"Downloading and converting {model_id} to ONNX format...")

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Export the model to ONNX using Optimum
model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)

# Save the model and tokenizer
model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)

print(f"Model successfully saved to {save_directory}")
