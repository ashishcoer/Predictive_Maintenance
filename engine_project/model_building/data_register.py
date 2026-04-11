from huggingface_hub.utils import RepositoryNotFoundError
from huggingface_hub import HfApi, create_repo
import os


repo_id = "Garg06/Predictive-Maintenance"
repo_type = "dataset"

# Initialize API client
api = HfApi(token=os.getenv("HF_TOKEN"))

# Check if the dataset repo exists; create if needed
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Repository '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Repository '{repo_id}' not found. Creating...")
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False)
    print(f"Repository '{repo_id}' created.")

# Upload the entire data folder to the repository
api.upload_folder(
    folder_path="engine_project/data",
    repo_id=repo_id,
    repo_type=repo_type,
)
print(f"Data uploaded to '{repo_id}'.")
