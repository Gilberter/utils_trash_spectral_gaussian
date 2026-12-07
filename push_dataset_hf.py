import os

from dotenv import load_dotenv
from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
load_dotenv()

hf_token = os.getenv("HF_TOKEN")

login(token=hf_token)

# Push your dataset files
upload_folder(
    folder_path="/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/cbox_dragon",
    path_in_repo="cbox_dragon",
    repo_id="Hensemberk/Synthetic-NESPOF-Dataset",
    repo_type="dataset",
)
