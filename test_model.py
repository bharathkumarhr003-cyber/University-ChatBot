  # backend/test_model.py
from langchain_community.llms import CTransformers
print("Attempting to load the model...")

try:
        llm = CTransformers(
            model="./Phi-3-mini-4k-instruct-q4.gguf",
            model_type="phi3",
            gpu_layers=0  # Forcing CPU to avoid hardware issues
        )
        print("\n✅✅✅ SUCCESS! The model loaded correctly. ✅✅✅")
except Exception as e:
        print(f"\n❌❌❌ FAILURE! The model failed to load. ❌❌❌")
        print(f"Error details: {e}")