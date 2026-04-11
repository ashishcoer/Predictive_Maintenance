from huggingface_hub import HfApi
import os

# Initialise the Hugging Face API client using the token from environment variables.
# The HF_TOKEN is stored as a GitHub secret and injected at runtime.
api = HfApi(token=os.getenv('HF_TOKEN'))

# Upload the entire deployment folder to the Hugging Face Space.
# The Space will serve the Streamlit app via Docker.
api.upload_folder(
    folder_path='engine_project/deployment',   # Local folder: Dockerfile, app.py, requirements.txt
    repo_id='Garg06/Engine-Predictive-Maintenance',  # Target HF Space repository
    repo_type='space',                         # Specifies this is a Hugging Face Space
    path_in_repo='',                           # Upload to the root of the Space
)
print('Deployment files pushed to Hugging Face Space successfully.')
